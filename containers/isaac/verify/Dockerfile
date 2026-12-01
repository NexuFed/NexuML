# Only for the in-pod decode check. The workstation does not contain a browser.
ARG VIEWER_IMAGE
FROM ${VIEWER_IMAGE} AS viewer
FROM mcr.microsoft.com/playwright:v1.63.0-noble-amd64@sha256:bc6ab0d6d44ff4826e4cb8c1e6d801e185bfc42bb0753f8e2a30efc70db054c7
WORKDIR /opt/verify
RUN npm install --ignore-scripts --no-audit --no-fund --no-save playwright-core@1.63.0
COPY --from=viewer /app/dist ./viewer
COPY decode.cjs .
USER pwuser
CMD ["bash", "-ec", "python3 -m http.server 8210 --bind 127.0.0.1 --directory viewer >/dev/null 2>&1 & exec node decode.cjs"]
