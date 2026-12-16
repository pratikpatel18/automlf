#!/bin/sh
# Creates buckets, an app user limited to those buckets, then exits.
set -eu
mc alias set local "${S3_ENDPOINT_URL}" "${MINIO_ROOT_USER}" "${MINIO_ROOT_PASSWORD}"
for b in "${S3_BUCKET_DATASETS}" "${S3_BUCKET_ARTIFACTS}" "${S3_BUCKET_EXPORTS}" "${S3_BUCKET_MLFLOW}"; do
  mc mb --ignore-existing "local/$b"
done
cat > /tmp/policy.json <<JSON
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":["s3:*"],"Resource":[
"arn:aws:s3:::${S3_BUCKET_DATASETS}","arn:aws:s3:::${S3_BUCKET_DATASETS}/*",
"arn:aws:s3:::${S3_BUCKET_ARTIFACTS}","arn:aws:s3:::${S3_BUCKET_ARTIFACTS}/*",
"arn:aws:s3:::${S3_BUCKET_EXPORTS}","arn:aws:s3:::${S3_BUCKET_EXPORTS}/*",
"arn:aws:s3:::${S3_BUCKET_MLFLOW}","arn:aws:s3:::${S3_BUCKET_MLFLOW}/*"]}]}
JSON
mc admin policy create local automl-app-policy /tmp/policy.json || true
mc admin user add local "${S3_ACCESS_KEY}" "${S3_SECRET_KEY}" || true
mc admin policy attach local automl-app-policy --user "${S3_ACCESS_KEY}" || true
echo "minio-init done"
