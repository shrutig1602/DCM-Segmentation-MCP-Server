# """
# orthanc_client.py

# Minimal REST client for the parts of the Orthanc API this MCP server needs:
# - browsing studies/series/instances
# - downloading an instance's raw DICOM file
# - uploading a new DICOM file (the overlay result)

# Reference: https://orthanc.uclouvain.be/book/users/rest.html
# """

# from __future__ import annotations

# import os
# from dataclasses import dataclass
# from typing import Optional

# import requests


# @dataclass
# class OrthancConfig:
#     base_url: str
#     username: Optional[str] = None
#     password: Optional[str] = None

#     @classmethod
#     def from_env(cls) -> "OrthancConfig":
#         base_url = os.environ.get("ORTHANC_URL", "http://localhost:8042").rstrip("/")
#         username = os.environ.get("ORTHANC_USERNAME")
#         password = os.environ.get("ORTHANC_PASSWORD")
#         return cls(base_url=base_url, username=username, password=password)

#     @property
#     def auth(self):
#         if self.username is not None:
#             return (self.username, self.password or "")
#         return None


# class OrthancClient:
#     def __init__(self, config: Optional[OrthancConfig] = None, timeout: int = 60):
#         self.config = config or OrthancConfig.from_env()
#         self.timeout = timeout

#     # -- internal helpers ---------------------------------------------------

#     def _url(self, path: str) -> str:
#         return f"{self.config.base_url}/{path.lstrip('/')}"

#     def _get(self, path: str, **kwargs):
#         resp = requests.get(self._url(path), auth=self.config.auth, timeout=self.timeout, **kwargs)
#         resp.raise_for_status()
#         return resp

#     def _post(self, path: str, data=None, json=None, **kwargs):
#         resp = requests.post(
#             self._url(path), data=data, json=json, auth=self.config.auth,
#             timeout=self.timeout, **kwargs,
#         )
#         resp.raise_for_status()
#         return resp

#     # -- browsing -------------------------------------------------------

#     def list_studies(self, limit: int = 20):
#         """Return recent studies with their main DICOM tags.

#         Orthanc doesn't sort /studies chronologically by default, so we use
#         /changes to find the most recently created study resources and
#         expand each one.
#         """
#         changes_resp = self._get(
#             "changes", params={"limit": max(limit * 4, 50), "last": "true"}
#         ).json()
#         seen = []
#         for change in reversed(changes_resp.get("Changes", [])):
#             if change.get("ChangeType") == "NewStudy":
#                 study_id = change["ID"]
#                 if study_id not in seen:
#                     seen.append(study_id)
#             if len(seen) >= limit:
#                 break

#         # Fallback: if /changes is empty (e.g. changes log was purged),
#         # just list whatever studies exist.
#         if not seen:
#             seen = self._get("studies").json()[:limit]

#         studies = []
#         for study_id in seen:
#             studies.append(self.get_study(study_id))
#         return studies

#     def get_study(self, study_id: str) -> dict:
#         return self._get(f"studies/{study_id}").json()

#     def get_series(self, series_id: str) -> dict:
#         return self._get(f"series/{series_id}").json()

#     def get_instance_tags(self, instance_id: str) -> dict:
#         return self._get(f"instances/{instance_id}/simplified-tags").json()

#     def list_series_in_study(self, study_id: str) -> list[dict]:
#         study = self.get_study(study_id)
#         return [self.get_series(sid) for sid in study.get("Series", [])]

#     def list_instances_in_series(self, series_id: str) -> list[str]:
#         series = self.get_series(series_id)
#         return series.get("Instances", [])

#     # -- download / upload ------------------------------------------------

#     def download_instance_file(self, instance_id: str) -> bytes:
#         return self._get(f"instances/{instance_id}/file").content

#     def upload_dicom(self, dicom_bytes: bytes) -> dict:
#         """POST raw DICOM bytes to Orthanc. Returns Orthanc's JSON response,
#         which includes the new instance ID, status (Success/AlreadyStored),
#         and parent study/series IDs.
#         """
#         resp = self._post(
#             "instances", data=dicom_bytes,
#             headers={"Content-Type": "application/dicom"},
#         )
#         return resp.json()



"""
orthanc_client.py

REST client for the parts of the Orthanc API this MCP server needs:
- browsing patients/studies/series/instances (full DICOM hierarchy)
- downloading an instance's raw DICOM file
- uploading a new DICOM file (the overlay result)
- extracting an Encapsulated PDF report from an instance
- resolving DICOM UIDs to Orthanc's internal IDs

Reference: https://orthanc.uclouvain.be/book/users/rest.html
"""

from __future__ import annotations
                  
import io
import os
from dataclasses import dataclass
from typing import Optional

import pydicom
import requests
from PyPDF2 import PdfReader


@dataclass
class OrthancConfig:
    base_url: str
    username: Optional[str] = None
    password: Optional[str] = None
    verify_ssl: bool = True

    @classmethod
    def from_env(cls) -> "OrthancConfig":
        base_url = os.environ.get("ORTHANC_URL", "http://localhost:8042").rstrip("/")
        username = os.environ.get("ORTHANC_USERNAME")
        password = os.environ.get("ORTHANC_PASSWORD")
        verify_ssl = os.environ.get("ORTHANC_VERIFY_SSL", "true").lower() not in ("false", "0", "no")
        return cls(base_url=base_url, username=username, password=password, verify_ssl=verify_ssl)

    @property
    def auth(self):
        if self.username is not None:
            return (self.username, self.password or "")
        return None


class OrthancClient:
    def __init__(self, config: Optional[OrthancConfig] = None, timeout: int = 60):
        self.config = config or OrthancConfig.from_env()
        self.timeout = timeout

    # -- internal helpers ---------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self.config.base_url}/{path.lstrip('/')}"

    def _get(self, path: str, **kwargs):
        resp = requests.get(
            self._url(path), auth=self.config.auth, timeout=self.timeout,
            verify=self.config.verify_ssl, **kwargs,
        )
        resp.raise_for_status()
        return resp

    def _post(self, path: str, data=None, json=None, **kwargs):
        resp = requests.post(
            self._url(path), data=data, json=json, auth=self.config.auth,
            timeout=self.timeout, verify=self.config.verify_ssl, **kwargs,
        )
        resp.raise_for_status()
        return resp

    # -- ID resolution --------------------------------------------------

    def resolve_id(self, identifier: str, expected_type: Optional[str] = None) -> str:
        """Accept either an Orthanc internal ID or a DICOM UID (PatientID,
        StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID) and return the
        Orthanc internal ID. Orthanc internal IDs are UUID-like and contain
        no dots; DICOM UIDs always contain dots, so that's used to decide
        whether a lookup is needed.

        expected_type, if given, is one of "Patient", "Study", "Series",
        "Instance" and is used to disambiguate/validate the lookup result.
        """
        if "." not in identifier:
            return identifier  # already looks like an Orthanc ID

        resp = self._post("tools/lookup", data=identifier).json()
        candidates = resp if isinstance(resp, list) else [resp]
        for entry in candidates:
            if expected_type is None or entry.get("Type") == expected_type:
                return entry["ID"]
        if candidates:
            return candidates[0]["ID"]
        raise ValueError(f"No Orthanc resource found for identifier: {identifier}")

    # -- patients ---------------------------------------------------------

    def list_patient_ids(self) -> list[str]:
        return self._get("patients").json()

    def get_patient(self, orthanc_patient_id: str) -> dict:
        return self._get(f"patients/{orthanc_patient_id}").json()

    def query_patients(
        self,
        name: Optional[str] = None,
        patient_id: Optional[str] = None,
        birth_date: Optional[str] = None,
    ) -> list[dict]:
        """Search patients by demographic attributes. Filtering is done
        client-side (case-insensitive partial match on name), since Orthanc
        patient IDs are usually few enough that this is fine. For large
        installations, prefer find_studies_by_patient_name's server-side
        /tools/find instead.
        """
        results = []
        for pid in self.list_patient_ids():
            meta = self.get_patient(pid)
            tags = meta.get("MainDicomTags", {})
            patient_name = tags.get("PatientName", "")

            if (not name or name.lower() in patient_name.lower()) and \
               (not patient_id or tags.get("PatientID") == patient_id) and \
               (not birth_date or tags.get("PatientBirthDate") == birth_date):
                results.append({
                    "OrthancPatientID": pid,
                    "PatientName": patient_name,
                    "PatientID": tags.get("PatientID"),
                    "BirthDate": tags.get("PatientBirthDate"),
                    "Sex": tags.get("PatientSex"),
                    "StudiesCount": len(meta.get("Studies", [])),
                })
        return results

    # -- studies ------------------------------------------------------------

    def list_studies(self, limit: int = 20) -> list[dict]:
        """Return recent studies with their main DICOM tags.

        Orthanc doesn't sort /studies chronologically by default, so we use
        /changes to find the most recently created study resources and
        expand each one.
        """
        changes_resp = self._get(
            "changes", params={"limit": max(limit * 4, 50), "last": "true"}
        ).json()
        seen = []
        for change in reversed(changes_resp.get("Changes", [])):
            if change.get("ChangeType") == "NewStudy":
                study_id = change["ID"]
                if study_id not in seen:
                    seen.append(study_id)
            if len(seen) >= limit:
                break

        if not seen:
            seen = self._get("studies").json()[:limit]

        return [self.get_study(sid) for sid in seen]

    def get_study(self, study_id: str) -> dict:
        return self._get(f"studies/{study_id}").json()

    def query_studies(
        self,
        patient_id: Optional[str] = None,
        date: Optional[str] = None,
        modality: Optional[str] = None,
        description: Optional[str] = None,
        accession_number: Optional[str] = None,
        study_uid: Optional[str] = None,
    ) -> list[dict]:
        """Search studies by attributes. patient_id here is the DICOM
        PatientID (not the Orthanc internal patient ID)."""
        results = []
        for sid in self._get("studies").json():
            meta = self.get_study(sid)
            study_tags = meta.get("MainDicomTags", {})
            patient_tags = meta.get("PatientMainDicomTags", {})
            modalities = meta.get("ModalitiesInStudy", [])

            if (not patient_id or patient_tags.get("PatientID") == patient_id) and \
               (not date or study_tags.get("StudyDate") == date) and \
               (not modality or modality in modalities) and \
               (not description or study_tags.get("StudyDescription") == description) and \
               (not accession_number or study_tags.get("AccessionNumber") == accession_number) and \
               (not study_uid or study_tags.get("StudyInstanceUID") == study_uid):
                results.append({
                    "OrthancStudyID": sid,
                    "PatientID": patient_tags.get("PatientID"),
                    "PatientName": patient_tags.get("PatientName"),
                    "StudyDate": study_tags.get("StudyDate"),
                    "Modalities": modalities,
                    "Description": study_tags.get("StudyDescription"),
                    "AccessionNumber": study_tags.get("AccessionNumber"),
                    "StudyUID": study_tags.get("StudyInstanceUID"),
                })
        return results

    def find_studies_by_patient_name(self, name: str, limit: int = 20) -> list[dict]:
        """Server-side search for studies belonging to patients matching
        `name` (case-insensitive substring/wildcard), via /tools/find.
        Preferred over query_studies for name-based lookups on larger
        Orthanc instances, since filtering happens server-side.
        """
        query = {
            "Level": "Study",
            "Query": {"PatientName": f"*{name}*"},
            "Expand": True,
            "Limit": limit,
        }
        return self._post("tools/find", json=query).json()

    # -- series ---------------------------------------------------------

    def get_series(self, series_id: str) -> dict:
        return self._get(f"series/{series_id}").json()

    def list_series_in_study(self, study_id: str) -> list[dict]:
        study = self.get_study(study_id)
        return [self.get_series(sid) for sid in study.get("Series", [])]

    def query_series(
        self,
        study_id: str,
        modality: Optional[str] = None,
        series_number: Optional[str] = None,
        description: Optional[str] = None,
        series_uid: Optional[str] = None,
    ) -> list[dict]:
        results = []
        for series in self._get(f"studies/{study_id}/series").json():
            tags = series.get("MainDicomTags", {})
            if (not modality or tags.get("Modality") == modality) and \
               (not series_number or tags.get("SeriesNumber") == series_number) and \
               (not description or tags.get("SeriesDescription") == description) and \
               (not series_uid or tags.get("SeriesInstanceUID") == series_uid):
                results.append({
                    "OrthancSeriesID": series.get("ID"),
                    "Modality": tags.get("Modality"),
                    "SeriesNumber": tags.get("SeriesNumber"),
                    "Description": tags.get("SeriesDescription"),
                    "SeriesUID": tags.get("SeriesInstanceUID"),
                    "InstancesCount": len(series.get("Instances", [])),
                })
        return results

    # -- instances ------------------------------------------------------

    def list_instances_in_series(self, series_id: str) -> list[str]:
        series = self.get_series(series_id)
        return series.get("Instances", [])

    def get_instance_tags(self, instance_id: str) -> dict:
        return self._get(f"instances/{instance_id}/simplified-tags").json()

    def query_instances(
        self,
        series_id: str,
        instance_number: Optional[str] = None,
        sop_instance_uid: Optional[str] = None,
    ) -> list[dict]:
        results = []
        for instance in self._get(f"series/{series_id}/instances").json():
            tags = instance.get("MainDicomTags", {})
            if (not instance_number or tags.get("InstanceNumber") == instance_number) and \
               (not sop_instance_uid or tags.get("SOPInstanceUID") == sop_instance_uid):
                results.append({
                    "OrthancInstanceID": instance.get("ID"),
                    "InstanceNumber": tags.get("InstanceNumber"),
                    "SOPInstanceUID": tags.get("SOPInstanceUID"),
                    "NumberOfFrames": tags.get("NumberOfFrames"),
                    "FileSize": instance.get("FileSize"),
                })
        return results

    # -- download / upload ------------------------------------------------

    def download_instance_file(self, instance_id: str) -> bytes:
        return self._get(f"instances/{instance_id}/file").content

    def upload_dicom(self, dicom_bytes: bytes) -> dict:
        """POST raw DICOM bytes to Orthanc. Returns Orthanc's JSON response,
        which includes the new instance ID, status (Success/AlreadyStored),
        and parent study/series IDs.
        """
        resp = self._post(
            "instances", data=dicom_bytes,
            headers={"Content-Type": "application/dicom"},
        )
        return resp.json()

    # -- PDF extraction ---------------------------------------------------

    ENCAPSULATED_PDF_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.104.1"

    def extract_pdf_text(self, instance_id: str) -> list[dict]:
        """Download an instance, verify it's an Encapsulated PDF, and
        return its text content page by page.

        Returns a list of {"page": n, "text": "..."} dicts on success, or
        a single-item list with an "error" or "warning" key on failure.
        """
        dicom_bytes = self.download_instance_file(instance_id)
        ds = pydicom.dcmread(io.BytesIO(dicom_bytes))

        sop_class_uid = str(ds.get("SOPClassUID", ""))
        if sop_class_uid != self.ENCAPSULATED_PDF_SOP_CLASS:
            return [{
                "error": "DICOM instance does not contain an Encapsulated PDF",
                "SOPClassUID": sop_class_uid,
            }]

        if "EncapsulatedDocument" not in ds:
            return [{"error": "EncapsulatedDocument tag not found in DICOM instance"}]

        reader = PdfReader(io.BytesIO(ds.EncapsulatedDocument))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages.append({"page": i + 1, "text": text.strip()})

        if not pages:
            return [{"warning": "PDF found but no extractable text (scanned image or empty PDF)"}]

        return pages