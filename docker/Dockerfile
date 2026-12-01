# CoppeliaSim 4.1 + PyRep + RLBench, the combination PyRep actually supports.
#
# Built for linux/amd64 on purpose: CoppeliaSim ships no arm64 Linux build, so on
# Apple Silicon this runs under emulation. Slow, but it is the configuration the
# Instant Policy authors used, and the same image runs natively on the HPC if a
# container runtime becomes available there.
FROM --platform=linux/amd64 ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/Madrid

# archive.ubuntu.com is unreachable from some networks (port 80 to Canonical's
# anycast IPs gets filtered), which makes apt fail with "Unable to locate
# package" for everything. Any full mirror works; override at build time with
#   --build-arg APT_MIRROR=http://<host>/ubuntu/
ARG APT_MIRROR=http://mirrors.edge.kernel.org/ubuntu/
RUN sed -i \
        -e "s|http://archive.ubuntu.com/ubuntu/|${APT_MIRROR}|g" \
        -e "s|http://security.ubuntu.com/ubuntu/|${APT_MIRROR}|g" \
        /etc/apt/sources.list

# --- system dependencies ----------------------------------------------------
# Qt/X11 libs are what CoppeliaSim links against; xvfb + mesa give it an
# offscreen GL context so vision sensors can render without a GPU.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget xz-utils git build-essential \
        python3 python3-dev python3-pip \
        xvfb x11-utils \
        libgl1-mesa-glx libgl1-mesa-dri libglu1-mesa mesa-utils \
        libx11-6 libxext6 libxrender1 libxtst6 libxi6 libxrandr2 libxcursor1 \
        libxcomposite1 libxdamage1 libxfixes3 libxcb1 libxkbcommon-x11-0 \
        libsm6 libice6 libxslt1.1 libdbus-1-3 libasound2 libnss3 \
        libfontconfig1 libfreetype6 \
        libglib2.0-0 \
        libjpeg-turbo8 libtiff5 libsodium23 \
        libavcodec58 libavformat58 libavutil56 libswscale5 \
    && rm -rf /var/lib/apt/lists/*
# libglib2.0-0 is required, not optional: libcoppeliaSim.so, the coppeliaSim
# binary and PyRep's _sim_cffi module all link libglib-2.0/libgthread-2.0, so
# without it `import pyrep` fails outright. The jpeg/tiff/sodium/ffmpeg libs are
# for CoppeliaSim's optional Image, ZMQ and VideoRecorder plugins. The ROS
# plugins' dependencies are intentionally absent: they are unused here, and
# CoppeliaSim just logs that those plugins could not load.

# --- CoppeliaSim 4.1 (the version PyRep requires) ---------------------------
ENV COPPELIASIM_ROOT=/opt/coppeliasim
RUN mkdir -p ${COPPELIASIM_ROOT} \
    && wget -q --show-progress --progress=dot:giga \
        https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz \
        -O /tmp/coppeliasim.tar.xz \
    && tar -xf /tmp/coppeliasim.tar.xz -C ${COPPELIASIM_ROOT} --strip-components=1 \
    && rm /tmp/coppeliasim.tar.xz

ENV LD_LIBRARY_PATH=${COPPELIASIM_ROOT}
ENV QT_QPA_PLATFORM_PLUGIN_PATH=${COPPELIASIM_ROOT}
# Fallback only, for commands run with --entrypoint bypassed, so Qt does not
# fail outright for lack of a display. The entrypoint gives every normal command
# a real Xvfb display and *unsets* this: "offscreen" suppresses the GL context
# CoppeliaSim's vision sensors render into, which would yield empty point clouds.
ENV QT_QPA_PLATFORM=offscreen
# Force software GL: there is no GPU in the container.
ENV LIBGL_ALWAYS_SOFTWARE=1

# --- PyRep ------------------------------------------------------------------
RUN python3 -m pip install --no-cache-dir --upgrade "pip<24" "setuptools<70" wheel
RUN git clone --depth 1 https://github.com/stepjam/PyRep.git /opt/PyRep \
    && cd /opt/PyRep \
    && python3 -m pip install --no-cache-dir -r requirements.txt \
    && python3 -m pip install --no-cache-dir .

# --- RLBench ----------------------------------------------------------------
RUN git clone --depth 1 https://github.com/stepjam/RLBench.git /opt/RLBench \
    && cd /opt/RLBench \
    && python3 -m pip install --no-cache-dir . \
    && python3 -m pip install --no-cache-dir "gymnasium==1.0.0a2"

# Scientific stack for the project's own code (CPU torch: no GPU here).
RUN python3 -m pip install --no-cache-dir \
        numpy scipy trimesh open3d-cpu 2>/dev/null || \
    python3 -m pip install --no-cache-dir numpy scipy trimesh

# --- torch + PyTorch Geometric ----------------------------------------------
# Evaluation queries the policy during rollouts, in the same process as the
# simulator, so the model has to be importable *here* - not just in the
# training environment.
#
# Versions are forced by the base image: Ubuntu 20.04 gives Python 3.8, and
# torch dropped cp38 wheels after 2.4.x. torch 2.4.0 is therefore the ceiling,
# and it is the newest release for which PyG also publishes cp38 wheels of the
# compiled extensions (torch_cluster 1.6.3+pt24cpu).
#
# The CPU index is deliberate: the default PyPI wheel drags in the whole CUDA
# runtime (~2.5 GB) for a container that has no GPU.
ARG TORCH_VERSION=2.4.0
RUN python3 -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_VERSION}"

# torch_cluster supplies fps() and radius(), which the graph construction needs;
# without it PyG raises at import of those ops rather than at install time.
RUN python3 -m pip install --no-cache-dir \
        -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+cpu.html" \
        torch_cluster torch_scatter
RUN python3 -m pip install --no-cache-dir "torch_geometric==2.6.1" pytest

# trimesh's CollisionManager is a thin wrapper over FCL and raises without it;
# Extension B's collision-aware pseudo-demonstrations depend on it.
RUN python3 -m pip install --no-cache-dir python-fcl

WORKDIR /workspace

# Every command gets a virtual X display, which CoppeliaSim needs even headless.
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
