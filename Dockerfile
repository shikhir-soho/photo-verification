FROM python:3.11-slim

ENV INSTALL_PATH /app
RUN mkdir -p $INSTALL_PATH
WORKDIR $INSTALL_PATH

# libgl1 / libglib2.0-0: required by opencv-contrib-python (installed with mediapipe)
# libegl1 / libgles2: required by mediapipe's Tasks API library (libmediapipe.so), even on CPU
# apt-get upgrade: picks up Debian security fixes not yet in the base image (e.g. zlib1g CVE-2026-85091)
RUN \
 apt-get update && apt-get upgrade -y && \
 apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 curl ca-certificates && \
 rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# pip/setuptools/wheel aren't needed at runtime. Removing them after the install also removes
# the urllib3 copy vendored inside pip, which image scanners flag (e.g. CVE-2026-97689).
RUN \
 pip3 install --upgrade pip && \
 python3 -m pip install --upgrade setuptools wheel && \
 python3 -m pip install -r requirements.txt --no-cache-dir && \
 python3 -m pip uninstall -y pip setuptools wheel

# Model weights are downloaded at build time and checksum-verified
COPY download_models.sh ./
# --with-auraface: comparison models are on in every environment (COMPARISON_MODELS=true, ~261 MB)
RUN MODELS_DIR=$INSTALL_PATH/models ./download_models.sh --with-auraface

# curl is only needed to download the models above. Removing it also removes libcurl and the Kerberos
# libraries it pulls in (libgssapi-krb5-2, libkrb5-3, libk5crypto3, libkrb5support0), which image scanners
# flag (e.g. CVE-2026-107364). Then apply any Debian security fixes released since the earlier layer was cached.
RUN \
 apt-get purge -y --auto-remove curl && \
 apt-get update && apt-get upgrade -y && \
 rm -rf /var/lib/apt/lists/* && \
 (dpkg -l | grep -E "krb5|k5crypto" || echo "No Kerberos libraries left in the image")

COPY . ./

# Change ownership and run as non root user. Use numerical ID to support runAsNonRoot in kubernetes
RUN chown -R 1000 $INSTALL_PATH
USER 1000:1000

ENV HOST=0.0.0.0 PORT=3000
EXPOSE 3000

# Run service
CMD ["python3", "server.py"]
