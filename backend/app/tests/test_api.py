def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_ingest_and_ask(client):
    r = client.post("/api/ingest")
    assert r.status_code == 200
    # Ask a deterministic question
    r2 = client.post("/api/ask", json={"query":"What is the refund window for small appliances?"})
    assert r2.status_code == 200
    data = r2.json()
    assert "citations" in data and len(data["citations"]) > 0
    assert "answer" in data and isinstance(data["answer"], str)

def test_acceptance_queries_citations(client):
    # ensure index is populated
    r = client.post("/api/ingest")
    assert r.status_code == 200

    q1 = "Can a customer return a damaged blender after 20 days?"
    r1 = client.post("/api/ask", json={"query": q1, "k": 4})
    assert r1.status_code == 200
    data1 = r1.json()
    cited_titles1 = {c["title"] for c in data1["citations"]}
    assert "Returns_and_Refunds.md" in cited_titles1
    assert "Warranty_Policy.md" in cited_titles1

    q2 = "What's the shipping SLA to East Malaysia for bulky items?"
    r2 = client.post("/api/ask", json={"query": q2, "k": 4})
    assert r2.status_code == 200
    data2 = r2.json()
    cited_titles2 = {c["title"] for c in data2["citations"]}
    assert "Delivery_and_Shipping.md" in cited_titles2
