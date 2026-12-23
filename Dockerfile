# DG-SQP (ICRA 2023): game-theoretic SQP solver vs ALGAMES, CPU only.
#
#   docker build -t osrr/zhu-edward__dgsqp:demo .
#   docker run --rm osrr/zhu-edward__dgsqp:demo
#
# The repository's main branch belongs to the later racing paper (arXiv 2404.00186).
# This image takes the last commit of the ICRA paper (arXiv 2203.16478), 128ae50,
# from GitHub. That version solves its QPs with OSQP (bundled with CasADi): no
# CPLEX, PATH or HSL is needed. It calls ca.mod, so it needs CasADi < 3.6.
# Full experiments: docker/run_paper.sh.
FROM python:3.8-slim-bookworm

RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends git ca-certificates libgfortran5 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Versions of September 2022, when the ICRA code was released
RUN pip install --no-cache-dir --retries 10 --timeout 60 numpy==1.23.3 scipy==1.9.1
RUN pip install --no-cache-dir --retries 10 --timeout 60 casadi==3.5.5
RUN pip install --no-cache-dir --retries 10 --timeout 60 osqp==0.6.2.post5 matplotlib==3.5.3

ARG DGSQP_COMMIT=128ae50b8e2cefe7eecd664a94c8798aded816ed
RUN git init -q /opt/DGSQP && cd /opt/DGSQP \
    && git remote add origin https://github.com/zhu-edward/DGSQP.git \
    && git fetch -q --depth 1 origin "${DGSQP_COMMIT}" \
    && git checkout -q FETCH_HEAD

COPY docker/ /opt/demo/
ENV PYTHONPATH=/opt/DGSQP PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

RUN useradd -m demo
USER demo
WORKDIR /home/demo
CMD ["bash", "/opt/demo/run_demo.sh"]
