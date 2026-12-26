#!/bin/sh
set -e

UNIDIC_VERSION="3.1.0+2021-08-31"
UNIDIC_URL="https://cotonoha-dic.s3-ap-northeast-1.amazonaws.com/unidic-3.1.0.zip"
UNIDIC_SHA256="638718c4c63625ab300de4c92c67925d54c0e9e3830009eaa992f29819d59c43"

curl -fsSL --retry 3 -o /tmp/unidic.zip "$UNIDIC_URL"
echo "$UNIDIC_SHA256  /tmp/unidic.zip" | sha256sum -c -
/app/.venv/bin/python -c "from unidic.download import download_and_clean; download_and_clean('$UNIDIC_VERSION', 'file:///tmp/unidic.zip')"
rm /tmp/unidic.zip
