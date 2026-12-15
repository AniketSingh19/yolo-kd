FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e . && pip install --no-cache-dir opencv-python-headless
ENTRYPOINT ["yolo-kd"]
# docker run --gpus all -v $PWD:/work -w /work yolo-kd distill --teacher yolo11m.pt --student yolo11s.pt --data data.yaml epochs=100
