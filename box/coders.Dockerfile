# The same box with two public coding tools, OpenCode and Pi (both MIT). They only see our door, never the key.
FROM node@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS tools
WORKDIR /tools
# No install scripts, and no version newer than the date limit of the project
RUN npm install --ignore-scripts --no-audit --no-fund --before=2026-12-19 opencode-ai@1.19.6 @earendil-works/pi-coding-agent@1.10.0
FROM paper-agent-box
USER root
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ripgrep git && rm -rf /var/lib/apt/lists/*
COPY --from=tools /usr/local/bin/node /usr/local/bin/node
COPY --from=tools /tools /tools
RUN ln -s "$(find /tools/node_modules -path '*opencode-linux-*/bin/opencode' -not -path '*musl*' -not -path '*baseline*' | head -1)" /usr/local/bin/opencode && ln -s /tools/node_modules/.bin/pi /usr/local/bin/pi
USER 65534:65534
WORKDIR /work
