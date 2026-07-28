FROM python:3.12-slim

WORKDIR /src

COPY . .

RUN pip install --no-cache-dir --timeout 320 --retries 20 -r  requirements.txt

CMD ["python", "train.py"]