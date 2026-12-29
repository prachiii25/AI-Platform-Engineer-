import os
from collections.abc import Iterator

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from io import BytesIO


FOLDER_MIME = "application/vnd.google-apps.folder"
DOC_MIME = "application/vnd.google-apps.document"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


class GoogleDrive:
    def __init__(self):
        credential_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "service_account.json")
        if not os.path.isfile(credential_path):
            raise RuntimeError(f"Google credentials not found: {credential_path}")
        folder_id = os.getenv("DRIVE_FOLDER_ID")
        if not folder_id:
            raise RuntimeError("DRIVE_FOLDER_ID must point to the shared Drive folder")
        credentials = service_account.Credentials.from_service_account_file(credential_path, scopes=SCOPES)
        self.service = build("drive", "v3", credentials=credentials, cache_discovery=False)
        self.folder_id = folder_id

    def files(self) -> Iterator[dict]:
        def walk(folder_id: str, parent_path: str = ""):
            token = None
            while True:
                response = self.service.files().list(
                    q=f"'{folder_id}' in parents and trashed = false",
                    fields="nextPageToken,files(id,name,mimeType,modifiedTime,md5Checksum,size)",
                    pageSize=1000, pageToken=token,
                ).execute()
                for item in response.get("files", []):
                    item["path"] = f"{parent_path}/{item['name']}".lstrip("/")
                    if item["mimeType"] == FOLDER_MIME:
                        yield from walk(item["id"], item["path"])
                    elif item["mimeType"] in {DOC_MIME, "application/pdf", "text/plain", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}:
                        yield item
                token = response.get("nextPageToken")
                if not token:
                    break
        yield from walk(self.folder_id)

    def download(self, item: dict) -> bytes:
        request = (self.service.files().export_media(fileId=item["id"], mimeType="text/plain")
                   if item["mimeType"] == DOC_MIME else self.service.files().get_media(fileId=item["id"]))
        stream = BytesIO()
        downloader = MediaIoBaseDownload(stream, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return stream.getvalue()
