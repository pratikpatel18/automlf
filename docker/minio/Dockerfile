# Official minio/mc images are no longer on Docker Hub; copy the static mc binary
# from Chainguard's client image into a small image that has a shell.
FROM chainguard/minio-client:latest@sha256:22eb4134f7aeea47620be87eb369e39734a19aa4bd7914d58391e70c7b483dd0 AS mc
FROM alpine:3.25@sha256:deacde40308b959536d03736c06b3d40e090189155a25fe244ec5c606cf9dc2e
COPY --from=mc /usr/bin/mc /usr/local/bin/mc
