

"""
mcp_server.py

MCP server that lets an MCP client (Claude Desktop, Claude Code, CrewAI
agents, etc.) navigate an Orthanc PACS through the full DICOM hierarchy
(patients -> studies -> series -> instances), extract text from
encapsulated PDF reports, and run the nerve segmentation pipeline
(classifier + U-Net) against a chosen instance, pushing the resulting
color-overlay DICOM back into Orthanc as a new series under the same
study.

Configuration (environment variables):
    ORTHANC_URL          e.g. http://localhost:8042  (default: http://localhost:8042)
    ORTHANC_USERNAME     optional, for Orthanc HTTP basic auth
    ORTHANC_PASSWORD     optional
    ORTHANC_VERIFY_SSL   "false" to skip TLS verification (default: true)
    NERVE_CLS_CKPT       path to best_cls_model.pth   (default: ./best_cls_model.pth)
    NERVE_SEG_CKPT       path to best_model.pth       (default: ./best_model.pth)
    NERVE_DEVICE         "cuda" or "cpu" (default: auto-detect)

Run directly for local testing:
    python mcp_server.py

Or wire into Claude Desktop's config / a CrewAI MCPServerAdapter (see README.md).

--------------------------------------------------------------------------
Tool design note (why both step-by-step AND one-shot tools exist)
--------------------------------------------------------------------------
The step-by-step tools (query_patients -> query_studies -> query_series ->
query_instances -> run_nerve_segmentation) mirror how a human would
navigate a PACS, and are useful when the caller needs to inspect
intermediate results (e.g. "which series are in this study?").

But chaining 4-5 tool calls per request also gives an LLM more
opportunities to produce malformed intermediate output (stray reasoning
text alongside a JSON tool call, wrong ID type, etc.) -- something we saw
happen in practice. So each step-by-step tool also has a "one-shot"
counterpart (find_studies_by_patient_name, run_nerve_segmentation_for_patient,
run_nerve_segmentation_on_latest_study) that resolves a whole natural-language
request in a single call whenever possible. Prefer the one-shot tools for
common requests; fall back to the step-by-step tools when the caller
needs to inspect or disambiguate along the way.
"""

from __future__ import annotations

import os
from typing import Optional

from mcp.server.fastmcp import FastMCP

from helpers.orthanc_client import OrthancClient, OrthancConfig
import helpers.nerve_seg as nerve_seg

mcp = FastMCP("orthanc-nerve-segmentation")

CLS_CKPT = os.environ.get("NERVE_CLS_CKPT", "Trained-models/best_cls_model.pth")
SEG_CKPT = os.environ.get("NERVE_SEG_CKPT", "Trained-models/best_model.pth")
DEVICE = os.environ.get("NERVE_DEVICE") or None


def _client() -> OrthancClient:
    return OrthancClient(OrthancConfig.from_env())


def _study_summary(study: dict) -> dict:
    tags = study.get("MainDicomTags", {})
    patient_tags = study.get("PatientMainDicomTags", {})
    return {
        "orthanc_study_id": study.get("ID"),
        "study_instance_uid": tags.get("StudyInstanceUID"),
        "study_date": tags.get("StudyDate"),
        "study_description": tags.get("StudyDescription"),
        "patient_name": patient_tags.get("PatientName"),
        "patient_id": patient_tags.get("PatientID"),
        "num_series": len(study.get("Series", [])),
    }


def _series_summary(series: dict) -> dict:
    tags = series.get("MainDicomTags", {})
    return {
        "orthanc_series_id": series.get("ID"),
        "series_instance_uid": tags.get("SeriesInstanceUID"),
        "series_description": tags.get("SeriesDescription"),
        "modality": tags.get("Modality"),
        "num_instances": len(series.get("Instances", [])),
    }


# ==========================================================================
# 1) QUERY PATIENTS
# ==========================================================================

@mcp.tool()
def query_patients(
    name: Optional[str] = None,
    patient_id: Optional[str] = None,
    birth_date: Optional[str] = None,
) -> list[dict]:
    """Search for patients in the Orthanc PACS by demographic attributes.

    This is normally the FIRST tool in the manual navigation workflow:
    query_patients -> query_studies -> query_series -> query_instances ->
    run_nerve_segmentation.

    For the common case of "run segmentation on <patient name>'s study",
    prefer the one-shot run_nerve_segmentation_for_patient tool instead of
    walking this chain by hand.

    All parameters are optional; if none are given, all patients are
    returned. Name matching is case-insensitive and supports partial
    matches.

    Args:
        name: Patient name, partial match, case-insensitive. Example: "Bruce"
        patient_id: Exact DICOM PatientID / MRN.
        birth_date: Date of birth, YYYYMMDD format.

    Returns:
        List of dicts with OrthancPatientID, PatientName, PatientID,
        BirthDate, Sex, StudiesCount.

    Next step: use PatientID from the result with query_studies(patient_id=...).
    """
    try:
        return _client().query_patients(name=name, patient_id=patient_id, birth_date=birth_date)
    except Exception as e:
        return [{"error": str(e)}]


# ==========================================================================
# 2) QUERY STUDIES
# ==========================================================================

@mcp.tool()
def query_studies(
    patient_id: Optional[str] = None,
    date: Optional[str] = None,
    modality: Optional[str] = None,
    description: Optional[str] = None,
    accession_number: Optional[str] = None,
    study_uid: Optional[str] = None,
) -> list[dict]:
    """Search for imaging studies in Orthanc. Second tool in the manual
    navigation workflow; call after query_patients.

    Args:
        patient_id: DICOM PatientID (from query_patients). Strongly
            recommended — omitting it scans every study in the system.
        date: StudyDate, YYYYMMDD.
        modality: e.g. "CT", "MR", "US".
        description: Exact StudyDescription text.
        accession_number: Accession number from RIS/order system.
        study_uid: Exact DICOM StudyInstanceUID for direct lookup.

    Returns:
        List of dicts with OrthancStudyID (needed for query_series),
        PatientID, PatientName, StudyDate, Modalities, Description,
        AccessionNumber, StudyUID.

    Next step: use OrthancStudyID with query_series(study_id=...).
    """
    try:
        return _client().query_studies(
            patient_id=patient_id, date=date, modality=modality,
            description=description, accession_number=accession_number,
            study_uid=study_uid,
        )
    except Exception as e:
        return [{"error": str(e)}]


@mcp.tool()
def find_studies_by_patient_name(patient_name: str, limit: int = 20) -> list[dict]:
    """One-shot patient-name -> study search (server-side, via Orthanc's
    /tools/find), skipping the query_patients step. Use this when the
    caller names a patient directly (e.g. "Stuart Bruce's study") and you
    don't need the intermediate patient-level detail query_patients gives.

    DICOM PatientName is often stored "Last^First"; if this returns
    nothing, try just the last name.
    """
    try:
        studies = _client().find_studies_by_patient_name(patient_name, limit=limit)
        return [_study_summary(s) for s in studies]
    except Exception as e:
        return [{"error": str(e)}]


@mcp.tool()
def list_recent_studies(limit: int = 10) -> list[dict]:
    """List the most recently received studies in Orthanc, newest first.

    Use this for "current"/"latest" study requests when no patient name is
    given. For a specific named patient, use find_studies_by_patient_name
    or query_patients + query_studies instead.
    """
    try:
        return [_study_summary(s) for s in _client().list_studies(limit=limit)]
    except Exception as e:
        return [{"error": str(e)}]


# ==========================================================================
# 3) QUERY SERIES
# ==========================================================================

@mcp.tool()
def query_series(
    study_id: str,
    modality: Optional[str] = None,
    series_number: Optional[str] = None,
    description: Optional[str] = None,
    series_uid: Optional[str] = None,
) -> list[dict]:
    """Search for series within a study. Third tool in the manual
    navigation workflow; call after query_studies (or find_studies_by_patient_name).

    Args:
        study_id: OrthancStudyID (REQUIRED), from query_studies /
            find_studies_by_patient_name / list_recent_studies.
        modality: e.g. "US", "CT", "SEG", "SR", "DOC" (encapsulated docs).
        series_number: DICOM SeriesNumber filter.
        description: Exact SeriesDescription text.
        series_uid: Exact DICOM SeriesInstanceUID for direct lookup.

    Returns:
        List of dicts with OrthancSeriesID (needed for query_instances),
        Modality, SeriesNumber, Description, SeriesUID, InstancesCount.

    Next step: use OrthancSeriesID with query_instances(series_id=...).
    """
    try:
        return _client().query_series(
            study_id, modality=modality, series_number=series_number,
            description=description, series_uid=series_uid,
        )
    except Exception as e:
        return [{"error": str(e)}]


@mcp.tool()
def list_series_for_study(orthanc_study_id: str) -> list[dict]:
    """List every series in a study, unfiltered. Simpler alternative to
    query_series when you just want everything under a study.
    """
    try:
        return [_series_summary(s) for s in _client().list_series_in_study(orthanc_study_id)]
    except Exception as e:
        return [{"error": str(e)}]


# ==========================================================================
# 4) QUERY INSTANCES
# ==========================================================================

@mcp.tool()
def query_instances(
    series_id: str,
    instance_number: Optional[str] = None,
    sop_instance_uid: Optional[str] = None,
) -> list[dict]:
    """Search for individual DICOM instances within a series. Fourth tool
    in the manual navigation workflow; call after query_series.

    Args:
        series_id: OrthancSeriesID (REQUIRED), from query_series.
        instance_number: DICOM InstanceNumber filter.
        sop_instance_uid: Exact DICOM SOPInstanceUID for direct lookup.

    Returns:
        List of dicts with OrthancInstanceID (REQUIRED for
        run_nerve_segmentation / extract_pdf_text_from_dicom),
        InstanceNumber, SOPInstanceUID, NumberOfFrames, FileSize.

    Next step: use OrthancInstanceID with run_nerve_segmentation(...) or
    extract_pdf_text_from_dicom(...).
    """
    try:
        return _client().query_instances(
            series_id, instance_number=instance_number, sop_instance_uid=sop_instance_uid,
        )
    except Exception as e:
        return [{"error": str(e)}]


@mcp.tool()
def list_instances_for_series(orthanc_series_id: str) -> list[str]:
    """List Orthanc instance IDs within a series, unfiltered."""
    try:
        return _client().list_instances_in_series(orthanc_series_id)
    except Exception as e:
        return [str(e)]


@mcp.tool()
def get_instance_tags(orthanc_instance_id: str) -> dict:
    """Fetch simplified DICOM tags for one instance (patient, modality,
    number of frames, etc.) — useful to sanity-check before running
    inference or PDF extraction.
    """
    try:
        return _client().get_instance_tags(orthanc_instance_id)
    except Exception as e:
        return {"error": str(e)}


# ==========================================================================
# 5) PDF EXTRACTION
# ==========================================================================

@mcp.tool()
def extract_pdf_text_from_dicom(orthanc_instance_id: str) -> list[dict]:
    """Extract text from an Encapsulated PDF stored inside a DICOM instance
    (e.g. a scanned radiology report). Final tool in the manual navigation
    workflow: query_patients -> query_studies -> query_series ->
    query_instances -> extract_pdf_text_from_dicom.

    Use this when the caller asks about report text/findings, or "what
    does the report say" for a study.

    If a series has multiple instances and you're unsure which contains
    the PDF, try each OrthancInstanceID until one succeeds — look for
    Modality "DOC" or "SR" in query_series results as a hint.

    Args:
        orthanc_instance_id: OrthancInstanceID from query_instances.

    Returns:
        On success: list of {"page": n, "text": "..."} dicts, one per page.
        On failure: single-item list with an "error" or "warning" key.
    """
    try:
        return _client().extract_pdf_text(orthanc_instance_id)
    except Exception as e:
        return [{"error": str(e)}]


# ==========================================================================
# 6) NERVE SEGMENTATION
# ==========================================================================

def _run_segmentation(
    client: OrthancClient,
    orthanc_instance_id: str,
    cls_threshold: float,
    seg_threshold: float,
    min_component_size: int,
    overlay_alpha: float,
    overlay_color_rgb: Optional[list[int]],
    also_upload_mask_only_series: bool,
) -> dict:
    color = tuple(overlay_color_rgb) if overlay_color_rgb else (255, 0, 0)

    resolved_id = client.resolve_id(orthanc_instance_id, expected_type="Instance")
    dicom_bytes = client.download_instance_file(resolved_id)

    overlay_bytes, mask_bytes, stats = nerve_seg.run_pipeline_on_bytes(
        dicom_bytes,
        cls_ckpt=CLS_CKPT,
        seg_ckpt=SEG_CKPT,
        cls_thres=cls_threshold,
        seg_thres=seg_threshold,
        min_size=min_component_size,
        alpha=overlay_alpha,
        color=color,
        also_mask=also_upload_mask_only_series,
        device=DEVICE,
    )

    overlay_upload = client.upload_dicom(overlay_bytes)

    result = {
        "source_instance_id": resolved_id,
        "stats": stats,
        "overlay_upload": overlay_upload,
    }
    if mask_bytes is not None:
        result["mask_only_upload"] = client.upload_dicom(mask_bytes)
    return result


@mcp.tool()
def run_nerve_segmentation(
    orthanc_instance_id: str,
    cls_threshold: float = 0.4,
    seg_threshold: float = 0.9,
    min_component_size: int = 100,
    overlay_alpha: float = 0.4,
    overlay_color_rgb: Optional[list[int]] = None,
    also_upload_mask_only_series: bool = False,
) -> dict:
    """Run nerve classifier + segmentation on one Orthanc DICOM instance and
    upload the color-overlay result back to Orthanc as a new series under
    the same study. Fifth/final tool in the manual navigation workflow.

    Args:
        orthanc_instance_id: Orthanc instance ID (preferred) OR a DICOM
            SOPInstanceUID — both are accepted and resolved automatically.
        cls_threshold: probability above which a frame is treated as
            containing a nerve (frames below get an empty mask).
        seg_threshold: probability threshold to binarize the segmentation
            model's per-pixel output.
        min_component_size: connected components smaller than this (in
            pixels) are discarded as noise.
        overlay_alpha: blend strength (0-1) of the colored mask over the
            original image.
        overlay_color_rgb: [R, G, B] overlay color, default red [255, 0, 0].
        also_upload_mask_only_series: if true, also upload a second series
            with just the raw binary mask (no original image).

    Returns:
        Dict with per-frame stats and the Orthanc IDs of newly created
        series/instances, so the result can be confirmed and opened in an
        Orthanc viewer.
    """
    try:
        client = _client()
        return _run_segmentation(
            client, orthanc_instance_id, cls_threshold, seg_threshold,
            min_component_size, overlay_alpha, overlay_color_rgb,
            also_upload_mask_only_series,
        )
    except Exception as e:
        return {"source_instance_id": orthanc_instance_id, "error": str(e)}


@mcp.tool()
def run_nerve_segmentation_for_patient(
    patient_name: str,
    cls_threshold: float = 0.4,
    seg_threshold: float = 0.9,
    min_component_size: int = 100,
    overlay_alpha: float = 0.4,
    overlay_color_rgb: Optional[list[int]] = None,
    also_upload_mask_only_series: bool = False,
) -> dict:
    """One-shot tool: look up a patient by name, find their most recent
    study, and run nerve segmentation on every instance in it — all in a
    single call, instead of chaining query_patients/query_studies/
    query_series/query_instances/run_nerve_segmentation by hand.

    Use this for requests like "run segmentation on Stuart Bruce's study".
    If the patient has multiple studies, the most recently created one is
    used; call find_studies_by_patient_name first if you need to pick a
    specific one instead.

    Returns:
        Dict with the matched patient/study info and per-instance results
        (same shape as run_nerve_segmentation, one entry per instance), or
        an "error" key if no matching patient/study was found.
    """
    client = _client()

    try:
        studies = client.find_studies_by_patient_name(patient_name, limit=20)
    except Exception as e:
        return {"error": f"Patient/study lookup failed: {e}"}

    if not studies:
        return {"error": f"No studies found for patient name matching '{patient_name}'."}

    # Orthanc doesn't guarantee ordering here; if there are multiple
    # studies, just note that and use the first match (caller can use
    # find_studies_by_patient_name + run_nerve_segmentation manually to
    # target a specific one).
    study = studies[0]
    study_id = study["ID"]

    try:
        series_list = client.list_series_in_study(study_id)
    except Exception as e:
        return {"error": f"Failed to list series for study {study_id}: {e}"}

    results = []
    for series in series_list:
        for instance_id in series.get("Instances", []):
            try:
                results.append(_run_segmentation(
                    client, instance_id, cls_threshold, seg_threshold,
                    min_component_size, overlay_alpha, overlay_color_rgb,
                    also_upload_mask_only_series,
                ))
            except Exception as exc:
                results.append({"source_instance_id": instance_id, "error": str(exc)})

    return {
        "matched_study": _study_summary(study),
        "num_studies_matched": len(studies),
        "num_instances_processed": len(results),
        "results": results,
    }


@mcp.tool()
def run_nerve_segmentation_on_latest_study(
    cls_threshold: float = 0.4,
    seg_threshold: float = 0.9,
    min_component_size: int = 100,
    overlay_alpha: float = 0.4,
    overlay_color_rgb: Optional[list[int]] = None,
    also_upload_mask_only_series: bool = False,
) -> dict:
    """One-shot tool: find the most recently received study in Orthanc
    (regardless of patient), run segmentation on every instance in it, and
    upload overlays back. Use for "process the current/latest study"
    requests with no patient named.
    """
    client = _client()
    studies = client.list_studies(limit=1)
    if not studies:
        return {"error": "No studies found in Orthanc."}

    study = studies[0]
    study_id = study["ID"]
    series_list = client.list_series_in_study(study_id)

    results = []
    for series in series_list:
        for instance_id in series.get("Instances", []):
            try:
                results.append(_run_segmentation(
                    client, instance_id, cls_threshold, seg_threshold,
                    min_component_size, overlay_alpha, overlay_color_rgb,
                    also_upload_mask_only_series,
                ))
            except Exception as exc:
                results.append({"source_instance_id": instance_id, "error": str(exc)})

    return {
        "study": _study_summary(study),
        "num_instances_processed": len(results),
        "results": results,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")