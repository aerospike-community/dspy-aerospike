# dspy-aerospike

`AerospikeRM` is a standalone vector retriever for [DSPy](https://dspy.ai/).
It returns the top matching passages from an existing Aerospike set using exact
cosine similarity. No DSPy fork or plugin registration is needed.

## Install

From this repository, on Python 3.11 or later:

```sh
python -m pip install .
```

The package installs DSPy 3.5+ (before 4.0) and Aerospike Python SDK 1.1.0.
All cluster nodes must run Aerospike Server 8.2.1 or later with native VECTOR
expressions and Top-K support.

## Use with DSPy

Pass a connected synchronous Aerospike cluster and a batch embedder that uses
the same model and vector dimension as your stored records.

```python
import dspy
from dspy_aerospike import AerospikeRM


def search(cluster, embedder, query):
    rm = AerospikeRM("test", "passages", cluster, embedder, k=3)
    with dspy.context(rm=rm):
        return dspy.Retrieve(k=3)(query).passages
```

The integration does not ingest data or close the cluster. Each record must
contain passage text in a string bin (`content` by default) and a finite,
nonzero native FLOAT32 `Vector` in another bin (`embedding` by default).
Override the bin names with `text_key` and `vector_key`. To get the cosine
scores as well as the text, call `rm(query)` directly and read `row.score` and
`row.long_text` from each result.

Each query scans the matching set; this is exact search, not ANN. The server
ranks up to 1,000 results per query. For larger `k`, the retriever streams text
and scores and finds the top results on the client.

## Tests

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

The live tests are opt-in and write and delete their own records in a disposable
`test` namespace. To run them on Linux with the included server fixture:

```sh
docker run --rm -d --name dspy-aerospike-test \
  --ulimit nofile=15000:15000 \
  -p 127.0.0.1:23000:3000 \
  -v "$PWD/tests/aerospike.conf:/etc/aerospike/aerospike.conf:ro" \
  --entrypoint /usr/bin/asd aerospike/aerospike-server-enterprise:8.2.1.0 \
  --config-file /etc/aerospike/aerospike.conf --foreground
DSPY_AEROSPIKE_INTEGRATION=1 python -m pytest
docker stop dspy-aerospike-test
```

To use a different disposable cluster, set `AEROSPIKE_HOST` and
`AEROSPIKE_PORT` (defaults: `127.0.0.1` and `23000`).

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute to this repository, including repo tooling and development environment setup.

## Security

For information on reporting security vulnerabilities, please see [SECURITY.md](SECURITY.md).

## License

See [LICENSE](LICENSE) for the Apache License 2.0 and [LICENSE-DSPY](LICENSE-DSPY)
for the MIT notice retained from the DSPy fork where the retriever originated.

## Support

For questions or issues, open an issue on GitHub.
