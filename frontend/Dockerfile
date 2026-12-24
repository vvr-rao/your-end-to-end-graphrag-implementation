# syntax=docker/dockerfile:1
# The UI: the React app built once, served by an unprivileged nginx. Built from
# the repository root (it carries LICENSE and NOTICE): see docker-compose.yml.
# VITE_API_BASE_URL is where the browser finds CHAT, VITE_INGESTION_BASE_URL
# INGESTION (none on Render: the tab is hidden); Settings can change both later.
# docker-compose.yml publishes them on 127.0.0.1:8000 and 127.0.0.1:8100.
FROM node:22.24.0-alpine3.24 AS build
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY docker/licenses/npm_packages.mjs /licenses/
RUN node /licenses/npm_packages.mjs /ui > /ui/npm-packages.json
COPY frontend/index.html frontend/postcss.config.js frontend/tailwind.config.ts frontend/tsconfig.json \
     frontend/tsconfig.node.json frontend/vite.config.ts ./
COPY frontend/src ./src
ARG VITE_API_BASE_URL=http://localhost:8000
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
ARG VITE_INGESTION_BASE_URL=http://localhost:8100
ENV VITE_INGESTION_BASE_URL=${VITE_INGESTION_BASE_URL}
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.31.7-alpine3.24 AS ui-base

# THIRD_PARTY_NOTICES from the Alpine packages of the final image and the npm
# packages bundled into the app (see backend/Dockerfile for what fails the build).
FROM python:3.12.16-slim-bookworm AS ui-notices
COPY docker/licenses /licenses
COPY --from=ui-base /lib/apk/db/installed /apk-installed
COPY --from=build /ui/npm-packages.json /npm-packages.json
COPY --from=build /ui/src /yegi-ui/src
RUN python /licenses/third_party_notices.py --image ui --out /THIRD_PARTY_NOTICES \
      --apk /apk-installed --npm /npm-packages.json --yegi-code /yegi-ui

FROM ui-base AS ui
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /ui/dist /usr/share/nginx/html
COPY LICENSE NOTICE /usr/share/licenses/yegi/
COPY --from=ui-notices /THIRD_PARTY_NOTICES /usr/share/licenses/yegi/
LABEL org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/vvr-rao/your-end-to-end-graphrag-implementation"
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
  CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8080/"]
