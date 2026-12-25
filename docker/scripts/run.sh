#!/usr/bin/env bash
set -euo pipefail

terminal_args=()
if [[ -t 0 && -t 1 ]]; then
	terminal_args+=(--tty)
fi

if [[ $# -eq 0 ]]; then
	set -- /bin/bash --login -i
fi

exec docker run --pull=never --rm --interactive \
	--name "${CONTAINER_NAME:-arc-dev}" \
	"${terminal_args[@]}" \
	--mount "type=bind,src=${HOME},dst=${HOME}" \
	--env "HOME=${HOME}" \
	--env "TERM=${TERM:-xterm-256color}" \
	--workdir "${HOME}" \
	"${IMAGE_NAME:-arc-dev:latest}" \
	"$@"
