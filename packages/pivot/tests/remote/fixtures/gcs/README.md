# Real GCS JSON API answers for run-cache row writes

Captured on 2026-11-30T06:33:22Z with `curl` against the real Cloud Storage JSON API, on a scratch
object of a real bucket, then deleted. Each answer is a body file and a `.status` file holding its
HTTP status code. The bucket name is replaced by `pivot-test-bucket` and the object's prefix by
`fixture`; nothing else is changed.

The requests, in order, on one object name `<prefix>/row.json`:

| Answer | Request | Status |
| --- | --- | --- |
| `create-1` | `POST /upload/storage/v1/b/<bucket>/o?uploadType=media&ifGenerationMatch=0&name=<row>` | 200 |
| `create-2` | the same request again: the object exists | 412 |
| `get-missing` | `GET /storage/v1/b/<bucket>/o/<prefix>%2Fnone.json?alt=media` | 404 |
| `metadata` | `GET /storage/v1/b/<bucket>/o/<row>` | 200 |
| `replace-1` | upload with `ifGenerationMatch=<metadata's generation>` | 200 |
| `replace-2` | the same upload again: that generation is now stale | 412 |
| `replace-deleted` | after `gcloud storage rm` of the row, upload with `ifGenerationMatch=<replace-1's generation>` | 412 |
