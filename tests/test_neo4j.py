"""Uji integrasi upload_aura.py ke Neo4j sungguhan.

Dilewati kecuali NEO4J_TEST_URI diset, mis.:
  docker run -d -p 7687:7687 -e NEO4J_AUTH=neo4j/skripsi-test-123 neo4j:5-community
  NEO4J_TEST_URI=bolt://localhost:7687 NEO4J_TEST_PASSWORD=skripsi-test-123 pytest tests/test_neo4j.py
PERINGATAN: tes ini MENGHAPUS isi database tujuan.
"""
import os
import re

import pytest

from conftest import run
from kgrec import KG

URI = os.environ.get("NEO4J_TEST_URI")
PW = os.environ.get("NEO4J_TEST_PASSWORD", "skripsi-test-123")
pytestmark = pytest.mark.skipif(not URI, reason="NEO4J_TEST_URI tidak diset")


def test_upload_and_cypher_matches_python(syn_data):
    run("upload_aura.py", "--data", syn_data, "--uri", URI, "--password", PW, "--wipe", "--yes", "--similar-k", "3")
    kg = KG(syn_data)
    a = kg.author_ids[int(kg.n_works_author.argmax())]
    out = run("upload_aura.py", "--data", syn_data, "--uri", URI, "--password", PW, "--recommend", a, "-k", "5")
    cypher_ids = re.findall(r"^\s*\d+\. .*?\((A\d+|NAME:[^)]+)\) skor=", out.split("Rekan dari rekan")[0], re.M)
    py_ids = [r["author_id"] for r in kg.recommend(a, 5, method="konten")]
    assert cypher_ids == py_ids
    stats = run("upload_aura.py", "--data", syn_data, "--uri", URI, "--password", PW, "--stats")
    assert "MEMINATI" in stats and "MIRIP" in stats
