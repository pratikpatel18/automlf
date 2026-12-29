from typing import BinaryIO

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from automl_forge.common.config import Settings, get_settings


class S3Storage:
    """Thin MinIO/S3 wrapper. Presigned URLs use the browser-reachable public endpoint."""

    def __init__(self, settings: Settings | None = None):
        s = settings or get_settings()
        common = {
            "aws_access_key_id": s.s3_access_key,
            "aws_secret_access_key": s.s3_secret_key,
            "region_name": "us-east-1",
            "config": Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                connect_timeout=3,
                read_timeout=15,
                retries={"max_attempts": 2},
            ),
        }
        self._c = boto3.client("s3", endpoint_url=s.s3_endpoint_url, **common)
        self._public = boto3.client("s3", endpoint_url=s.s3_public_endpoint_url, **common)
        self._expires = s.presigned_url_seconds

    def check_bucket(self, bucket: str) -> None:
        self._c.head_bucket(Bucket=bucket)

    def upload(
        self, bucket: str, key: str, data: bytes | BinaryIO, content_type: str | None = None
    ) -> None:
        extra = {"ContentType": content_type} if content_type else {}
        self._c.put_object(Bucket=bucket, Key=key, Body=data, **extra)

    def download(self, bucket: str, key: str) -> bytes:
        return self._c.get_object(Bucket=bucket, Key=key)["Body"].read()

    def exists(self, bucket: str, key: str) -> bool:
        try:
            self._c.head_object(Bucket=bucket, Key=key)
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True

    def delete(self, bucket: str, key: str) -> None:
        self._c.delete_object(Bucket=bucket, Key=key)

    def delete_folder(self, bucket: str, folder: str) -> None:
        pages = self._c.get_paginator("list_objects_v2")
        for page in pages.paginate(Bucket=bucket, Prefix=f"{folder}/"):
            for obj in page.get("Contents", []):
                self.delete(bucket, obj["Key"])

    def presign(self, bucket: str, key: str, expires: int | None = None) -> str:
        return self._public.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=expires or self._expires,
        )
