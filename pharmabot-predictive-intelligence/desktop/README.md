# Mac application

`make app` builds `out/PharmaBot-Predictive-Intelligence-mac-arm64.zip` for Apple silicon. For an Intel Mac run `npm run build -- --arch=x64` here.

The application opens on a recorded session and starts the real platform behind it with Docker Desktop. When the platform answers, the window switches to live data, already signed in as the operator. The first start builds the container images, which takes several minutes and needs the internet. Quitting stops the containers and keeps the data.

Version 2 keeps its data apart from version 1. When you no longer need the old data, remove it with `docker compose -p pharmabot-app down --volumes`.

It has no Apple developer signature, so macOS blocks the first start. Allow it once in System Settings, Privacy & Security, Open Anyway.

The operator password and the log are in the Platform menu.
