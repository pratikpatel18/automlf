#!/usr/bin/env bash
# Nightly backup (cron): both databases and the object store, 7 daily + 4 weekly kept.
# Copy backups/ off the VM, encrypted (S-INF-5). Restore: DEPLOYMENT.md §6.
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(date +%F); mkdir -p backups/minio
for db in automl mlflow; do
  docker compose exec -T postgres pg_dump -U postgres -Fc "$db" > "backups/${db}_$d.dump"
done
docker compose run --rm --no-deps --entrypoint sh -v "$PWD/backups/minio:/backup" minio-init -c \
  'mc alias set src http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" && mc mirror --overwrite src /backup'
[ "$(date +%u)" = 7 ] && for db in automl mlflow; do cp "backups/${db}_$d.dump" "backups/${db}_weekly_$d.dump"; done
# Off-VM copy, encrypted (S-INF-5): set BACKUP_GPG_RECIPIENT to a public key imported on the VM.
# The private key stays off the VM, so a stolen VM cannot read its own backups.
if [ -n "${BACKUP_GPG_RECIPIENT:-}" ]; then
  mkdir -p backups/offsite
  tar -C backups -cf - "automl_$d.dump" "mlflow_$d.dump" minio \
    | gpg --batch --yes --trust-model always --encrypt --recipient "$BACKUP_GPG_RECIPIENT" \
          --output "backups/offsite/automl-forge_$d.tar.gpg"
  find backups/offsite -name '*.tar.gpg' -mtime +7 -delete
  echo "encrypted: backups/offsite/automl-forge_$d.tar.gpg (copy it off the VM, e.g. rclone or scp)"
fi
find backups -maxdepth 1 -name '*_20*.dump' ! -name '*weekly*' -mtime +7 -delete
find backups -maxdepth 1 -name '*weekly*.dump' -mtime +28 -delete
