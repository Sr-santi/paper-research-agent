# Reads a PDF as Markdown with OCRia-nano-1.5, on the CPU. The models are downloaded when the image is built, so the container needs no network.
FROM python:3.12-slim
RUN pip install --no-cache-dir --only-binary=:all: liteparse==2.26.0 && useradd -m box
USER box
WORKDIR /home/box
RUN lit models pull ocria-nano
