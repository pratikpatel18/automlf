#!/bin/sh
# Runs once on first start. Shell (not .sql) so passwords come from the environment.
psql -v ON_ERROR_STOP=1 -U postgres <<SQL
CREATE USER ${AUTOML_DB_USER} WITH PASSWORD '${AUTOML_DB_PASSWORD}';
CREATE USER prefect WITH PASSWORD '${PREFECT_DB_PASSWORD}';
CREATE USER mlflow WITH PASSWORD '${MLFLOW_DB_PASSWORD}';
CREATE DATABASE ${AUTOML_DB} OWNER ${AUTOML_DB_USER};
CREATE DATABASE prefect OWNER prefect;
CREATE DATABASE mlflow OWNER mlflow;
SQL
psql -v ON_ERROR_STOP=1 -U postgres -d "${AUTOML_DB}" -c 'CREATE EXTENSION IF NOT EXISTS citext;'
