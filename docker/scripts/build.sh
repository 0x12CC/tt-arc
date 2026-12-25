#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd -- "${script_dir}/../.." && pwd)

exec docker build \
	--file "${project_dir}/docker/Dockerfile" \
	--target metal \
	--tag "${IMAGE_NAME:-arc-dev:latest}" \
	--build-arg "USER_NAME=$(id -un)" \
	--build-arg "USER_UID=$(id -u)" \
	--build-arg "USER_GID=$(id -g)" \
	--build-arg "USER_HOME=${HOME}" \
	"$@" \
	"${project_dir}"
