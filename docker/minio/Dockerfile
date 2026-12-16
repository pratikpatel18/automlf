# Official minio/mc images are no longer on Docker Hub; copy the static mc binary
# from Chainguard's client image into a small image that has a shell.
FROM chainguard/minio-client:latest AS mc
FROM alpine:3.20
COPY --from=mc /usr/bin/mc /usr/local/bin/mc
