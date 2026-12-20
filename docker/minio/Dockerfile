# Official minio/mc images are no longer on Docker Hub; copy the static mc binary
# from Chainguard's client image into a small image that has a shell.
FROM chainguard/minio-client:latest@sha256:22eb4134f7aeea47620be87eb369e39734a19aa4bd7914d58391e70c7b483dd0 AS mc
FROM alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc
COPY --from=mc /usr/bin/mc /usr/local/bin/mc
