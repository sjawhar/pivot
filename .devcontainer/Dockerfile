ARG PYTHON_VERSION=3.13.9
ARG UV_VERSION=0.13.15

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM python:${PYTHON_VERSION}-bookworm AS python
ARG UV_PROJECT_ENVIRONMENT=/opt/python
ENV PATH=${UV_PROJECT_ENVIRONMENT}/bin:$PATH

FROM python AS builder
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_COMPILE_BYTECODE=1
ENV UV_NO_INSTALLER_METADATA=1
ENV UV_LINK_MODE=copy

WORKDIR /source
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync \
        --all-extras \
        --all-groups \
        --frozen \
        --no-install-workspace

FROM python
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get update \
 && apt-get install -y --no-install-recommends \
        bash-completion \
        curl \
        git \
        jq \
        less \
        locales \
        nano \
        rsync \
        unzip \
 && sed -i -e 's/# en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' /etc/locale.gen \
 && locale-gen en_US.UTF-8

COPY --from=uv /uv /uvx /usr/local/bin/
RUN echo 'eval "$(uv generate-shell-completion bash)"' >> /etc/bash_completion.d/uv

ARG APP_USER=pivot
ARG APP_UID=1000
ARG APP_GID=1000
ARG APP_DIR=/home/${APP_USER}/app

RUN groupadd -g ${APP_GID} ${APP_USER} \
    && useradd -m -u ${APP_UID} -g ${APP_USER} -s /bin/bash ${APP_USER} \
    && mkdir -p ${APP_DIR} \
    && chown -R ${APP_UID}:${APP_GID} ${APP_DIR}

# incremental-python, a member of the workspace, is built from packages/incremental-python with Rust
# 1.98 or newer, and Cargo fetches its engine from Legion by git (docs/contributing/setup.md).
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo CARGO_NET_GIT_FETCH_WITH_CLI=true
ENV PATH=${CARGO_HOME}/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain 1.98.0 --no-modify-path \
 && chown -R ${APP_UID}:${APP_GID} ${RUSTUP_HOME} ${CARGO_HOME}

COPY --from=builder --chown=${APP_UID}:${APP_GID} ${UV_PROJECT_ENVIRONMENT} ${UV_PROJECT_ENVIRONMENT}

WORKDIR ${APP_DIR}
COPY --chown=${APP_UID}:${APP_GID} . .
# Cargo's fetch of Legion (about 1.4 GiB) and the build stay in caches of the build, out of the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/opt/cargo/git \
    --mount=type=cache,target=/opt/cargo/registry \
    --mount=type=cache,target=/tmp/cargo-target \
    CARGO_TARGET_DIR=/tmp/cargo-target uv sync \
        --all-extras \
        --all-groups \
        --locked \
 && find ${UV_PROJECT_ENVIRONMENT} -user root -exec chown ${APP_UID}:${APP_GID} {} +
# The user's own builds write to Cargo's home: its folders here are those the caches were mounted on.
RUN mkdir -p ${CARGO_HOME}/git ${CARGO_HOME}/registry && chown -R ${APP_UID}:${APP_GID} ${CARGO_HOME}

USER ${APP_USER}
