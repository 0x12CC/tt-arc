# syntax=docker/dockerfile:1
ARG UBUNTU_VERSION=24.04
FROM ubuntu:${UBUNTU_VERSION} AS base

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
	build-essential g++-14 ca-certificates cmake curl git jq ninja-build pkg-config \
	python3 python3-dev python3-venv xz-utils \
	libcapstone-dev libedit-dev libhwloc-dev libnuma-dev libssl-dev libtbb-dev \
	libxml2-dev libzstd-dev nlohmann-json3-dev zlib1g-dev \
	&& rm -rf /var/lib/apt/lists/*

FROM base AS toolchains

ENV PATH=/usr/lib/llvm-23/bin:${PATH} \
	CC=clang \
	CXX=clang++ \
	LLVM_DIR=/usr/lib/llvm-23/lib/cmake/llvm \
	Clang_DIR=/usr/lib/llvm-23/lib/cmake/clang

RUN curl --fail --silent --show-error --location --retry 3 \
		https://apt.llvm.org/llvm-snapshot.gpg.key -o /usr/share/keyrings/llvm.asc \
	&& . /etc/os-release \
	&& printf 'deb [signed-by=/usr/share/keyrings/llvm.asc] https://apt.llvm.org/%s/ llvm-toolchain-%s-23 main\n' \
		"${VERSION_CODENAME}" "${VERSION_CODENAME}" > /etc/apt/sources.list.d/llvm.list \
	&& apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
		llvm-23 llvm-23-dev clang-23 libclang-23-dev libclang-cpp23-dev \
		lld-23 clangd-23 clang-format-23 clang-tidy-23 \
	&& rm -rf /var/lib/apt/lists/* \
	&& mkdir -p /opt/tenstorrent \
	&& clang --version \
	&& llvm-config --version \
	&& test -f "${LLVM_DIR}/LLVMConfig.cmake" \
	&& test -f "${Clang_DIR}/ClangConfig.cmake"

FROM toolchains AS development
ARG USER_NAME=dev
ARG USER_UID=1000
ARG USER_GID=1000
ARG USER_HOME=/home/${USER_NAME}

RUN test "${USER_UID}" -gt 0 && test "${USER_GID}" -gt 0 \
	&& [[ "${USER_HOME}" = /* && "${USER_HOME}" != / ]] \
	&& if id ubuntu &>/dev/null; then userdel --remove ubuntu; fi \
	&& if ! getent group "${USER_GID}" >/dev/null; then groupadd --gid "${USER_GID}" "${USER_NAME}"; fi \
	&& useradd --uid "${USER_UID}" --gid "${USER_GID}" --home-dir "${USER_HOME}" \
		--create-home --shell /bin/bash "${USER_NAME}" \
	&& install -d -o "${USER_UID}" -g "${USER_GID}" /workspace /opt/tenstorrent

ENV HOME=${USER_HOME} \
	USER=${USER_NAME} \
	LOGNAME=${USER_NAME}
USER ${USER_NAME}
WORKDIR /workspace
CMD ["/bin/bash", "--login"]

FROM development AS metal
ARG METAL_REF=latest
ARG METAL_PACKAGE_UBUNTU=24.04
ARG TTSIM_REF=v1.11.5
USER root

# Unauthenticated GitHub API requests share a rate limit per IP address, and
# GitHub-hosted runners share addresses. CI passes its token as the
# github_token secret. A build without the secret makes the request without a
# token. The token goes to curl through a header file, so it never appears in
# an argument list or a shell trace.
RUN --mount=type=secret,id=github_token,required=false \
	release_endpoint="${METAL_REF}" \
	&& if [[ "${METAL_REF}" != latest ]]; then release_endpoint="tags/${METAL_REF}"; fi \
	&& mkdir -p /tmp/metalium \
	&& auth_args=() \
	&& if [[ -s /run/secrets/github_token ]]; then \
		{ printf 'Authorization: Bearer '; cat /run/secrets/github_token; } > /tmp/metalium/auth-header; \
		auth_args=(--header @/tmp/metalium/auth-header); \
		echo 'Looking up the tt-metal release with the github_token secret'; \
	fi \
	&& curl --fail --silent --show-error --location --retry 3 "${auth_args[@]}" \
		"https://api.github.com/repos/tenstorrent/tt-metal/releases/${release_endpoint}" \
		-o /tmp/metalium/release.json \
	&& arch="$(dpkg --print-architecture)" \
	&& for package in tt-metalium tt-metalium-dev tt-metalium-jit; do \
		url="$(jq -er --arg prefix "${package}_" \
			--arg suffix ".ubuntu${METAL_PACKAGE_UBUNTU}_${arch}.deb" \
			'[.assets[] | select(.name | startswith($prefix) and endswith($suffix))] \
			| if length == 1 then .[0].browser_download_url else error("Expected one matching Metalium package") end' \
			/tmp/metalium/release.json)" || exit "$?"; \
		curl --fail --silent --show-error --location --retry 3 \
			"${url}" -o "/tmp/metalium/${package}.deb" || exit "$?"; \
	done \
	&& apt-get update \
	&& DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends /tmp/metalium/*.deb \
	&& ldconfig \
	&& test -f /usr/lib/cmake/tt-metalium/tt-metalium-config.cmake \
	&& rm -rf /tmp/metalium /var/lib/apt/lists/*

RUN arch="$(dpkg --print-architecture)" \
	&& case "${arch}" in \
		amd64) simulator_suffix= ;; \
		arm64) simulator_suffix=_aarch64 ;; \
		*) printf 'Unsupported ttsim architecture: %s\n' "${arch}" >&2; exit 1 ;; \
	esac \
	&& install -d /opt/tenstorrent/ttsim/blackhole \
	&& curl --fail --silent --show-error --location --retry 3 \
		"https://github.com/tenstorrent/ttsim/releases/download/${TTSIM_REF}/libttsim_bh${simulator_suffix}.so" \
		-o /opt/tenstorrent/ttsim/blackhole/libttsim.so \
	&& install -m 644 /usr/libexec/tt-metalium/tt_metal/soc_descriptors/blackhole_140_arch.yaml \
		/opt/tenstorrent/ttsim/blackhole/soc_descriptor.yaml

USER ${USER_NAME}
