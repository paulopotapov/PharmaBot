FROM node:24-alpine AS build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY digital-twin /app/digital-twin
COPY cad-models/pharmabot.glb /app/cad-models/
COPY frontend ./
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.29-alpine
COPY infrastructure/docker/nginx.conf /etc/nginx/templates/default.conf.template
COPY --from=build /app/frontend/dist /usr/share/nginx/html
ENV API_UPSTREAM=api:8000 TRUSTED_PROXY=127.0.0.1
