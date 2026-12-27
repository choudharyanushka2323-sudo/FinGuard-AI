
import { useState } from "react";
import "./App.css";

const initialForm = {
  step: "100",
  amount: "5000",
  oldbalance_org: "10000",
  oldbalance_dest: "2000",
  transaction_type: "TRANSFER",
};

function App() {
  const [form, setForm] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));

    setResult(null);
    setError("");
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    setLoading(true);
    setResult(null);
    setError("");

    try {
      const response = await fetch("https://finguard-ai-1w8h.onrender.com/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          step: Number(form.step),
          amount: Number(form.amount),
          oldbalance_org: Number(form.oldbalance_org),
          oldbalance_dest: Number(form.oldbalance_dest),
          transaction_type: form.transaction_type,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to process transaction."
        );
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message ||
          "Could not connect to the API. Check whether FastAPI is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const resetForm = () => {
    setForm(initialForm);
    setResult(null);
    setError("");
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">F</div>
          <div>
            <h2>FinGuard<span> AI</span></h2>
            <p>FRAUD INTELLIGENCE</p>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="navigation">
          <a href="#dashboard" className="nav-item active">
            <span>▦</span> Dashboard
          </a>
          <a href="#analyzer" className="nav-item">
            <span>⌕</span> Transaction Analyzer
          </a>
          <a href="#model" className="nav-item">
            <span>◈</span> Model Insights
          </a>
        </nav>

        <div className="sidebar-bottom">
          <div className="security-card">
            <div className="security-icon">✦</div>
            <h3>AI Protection</h3>
            <p>Intelligent transaction screening powered by machine learning.</p>
          </div>
          <div className="sidebar-footer">
            <span className="online-dot"></span>
            Local environment
          </div>
        </div>
      </aside>

      <main className="main-content" id="dashboard">
        <header className="topbar">
          <div>
            <p className="breadcrumb">WORKSPACE / DASHBOARD</p>
            <h1>Fraud Detection Dashboard</h1>
          </div>

          <div className="topbar-right">
            <div className="system-status">
              <span className="online-dot"></span>
              API connection
            </div>
            <div className="avatar">FG</div>
          </div>
        </header>

        <section className="welcome-section">
          <div>
            <p className="eyebrow">FINANCIAL SECURITY INTELLIGENCE</p>
            <h2>Welcome to <span>FinGuard AI.</span></h2>
            <p className="welcome-text">
              Analyze financial transactions and identify suspicious activity
              using machine learning.
            </p>
          </div>
          <div className="hero-symbol">◈</div>
        </section>

        <section className="stats-grid" id="model">
          <div className="stat-card">
            <div className="stat-top">
              <span>ML MODEL</span>
              <span className="stat-icon blue">◈</span>
            </div>
            <h3>Logistic Regression</h3>
            <p>Pre-transaction classifier</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>DECISION THRESHOLD</span>
              <span className="stat-icon purple">⌁</span>
            </div>
            <h3>0.94%</h3>
            <p>Fraud probability threshold</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>TEST RECALL</span>
              <span className="stat-icon green">✓</span>
            </div>
            <h3>99.88%</h3>
            <p>Held-out test evaluation</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>TEST PR-AUC</span>
              <span className="stat-icon orange">⌁</span>
            </div>
            <h3>0.2972</h3>
            <p>Precision-recall performance</p>
          </div>
        </section>

        <section className="workspace-grid">
          <div className="panel analyzer-panel" id="analyzer">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">PREDICTION ENGINE</p>
                <h2>Transaction Analyzer</h2>
                <p className="panel-description">
                  Enter transaction details to evaluate fraud risk.
                </p>
              </div>
              <div className="panel-icon">⌕</div>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="form-grid">
                <div className="form-group">
                  <label htmlFor="step">Transaction Step</label>
                  <input
                    id="step"
                    name="step"
                    type="number"
                    min="0"
                    step="1"
                    value={form.step}
                    onChange={handleChange}
                    required
                  />
                  <small>Time step in the simulation</small>
                </div>

                <div className="form-group">
                  <label htmlFor="amount">Transaction Amount (₹)</label>
                  <input
                    id="amount"
                    name="amount"
                    type="number"
                    min="0"
                    step="any"
                    value={form.amount}
                    onChange={handleChange}
                    required
                  />
                  <small>Amount being transferred</small>
                </div>

                <div className="form-group">
                  <label htmlFor="oldbalance_org">Sender Old Balance (₹)</label>
                  <input
                    id="oldbalance_org"
                    name="oldbalance_org"
                    type="number"
                    min="0"
                    step="any"
                    value={form.oldbalance_org}
                    onChange={handleChange}
                    required
                  />
                  <small>Balance before transaction</small>
                </div>

                <div className="form-group">
                  <label htmlFor="oldbalance_dest">Receiver Old Balance (₹)</label>
                  <input
                    id="oldbalance_dest"
                    name="oldbalance_dest"
                    type="number"
                    min="0"
                    step="any"
                    value={form.oldbalance_dest}
                    onChange={handleChange}
                    required
                  />
                  <small>Receiver's previous balance</small>
                </div>

                <div className="form-group full-width">
                  <label htmlFor="transaction_type">Transaction Type</label>
                  <select
                    id="transaction_type"
                    name="transaction_type"
                    value={form.transaction_type}
                    onChange={handleChange}
                  >
                    <option value="CASH_IN">CASH IN</option>
                    <option value="CASH_OUT">CASH OUT</option>
                    <option value="DEBIT">DEBIT</option>
                    <option value="PAYMENT">PAYMENT</option>
                    <option value="TRANSFER">TRANSFER</option>
                  </select>
                  <small>Select the transaction category</small>
                </div>
              </div>

              <div className="form-actions">
                <button
                  type="button"
                  className="reset-button"
                  onClick={resetForm}
                  disabled={loading}
                >
                  Reset
                </button>

                <button
                  type="submit"
                  className="analyze-button"
                  disabled={loading}
                >
                  {loading ? (
                    <>
                      <span className="spinner"></span>
                      Analyzing...
                    </>
                  ) : (
                    <>
                      Analyze Transaction <span>→</span>
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>

          <div className="panel result-panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">AI ANALYSIS</p>
                <h2>Prediction Result</h2>
                <p className="panel-description">
                  Your transaction risk assessment.
                </p>
              </div>
              <div className="panel-icon">◈</div>
            </div>

            {!result && !loading && !error && (
              <div className="empty-result">
                <div className="empty-icon">⌁</div>
                <h3>Awaiting Analysis</h3>
                <p>
                  Submit a transaction to receive its fraud prediction and
                  probability score.
                </p>
                <div className="empty-line"></div>
                <span>MODEL STATUS: READY TO ANALYZE</span>
              </div>
            )}

            {loading && (
              <div className="loading-result">
                <div className="large-spinner"></div>
                <h3>Analyzing Transaction</h3>
                <p>Sending transaction data to the ML prediction engine...</p>
              </div>
            )}

            {error && (
              <div className="error-result">
                <div className="error-icon">!</div>
                <h3>Analysis Failed</h3>
                <p>{error}</p>
                <small>Check that your FastAPI server is running.</small>
              </div>
            )}

            {result && (
              <div className="prediction-result">
                <div
                  className={`result-status ${
                    result.prediction === "FRAUD" ? "fraud" : "legitimate"
                  }`}
                >
                  <span>
                    {result.prediction === "FRAUD" ? "!" : "✓"}
                  </span>
                </div>

                <p className="result-label">MODEL CLASSIFICATION</p>

                <h3
                  className={
                    result.prediction === "FRAUD"
                      ? "fraud-text"
                      : "legitimate-text"
                  }
                >
                  {result.prediction}
                </h3>

                <p className="result-description">
                  {result.prediction === "FRAUD"
                    ? "The model has flagged this transaction as potentially fraudulent."
                    : "The model has classified this transaction as legitimate."}
                </p>

                <div className="probability-section">
                  <div className="probability-heading">
                    <span>Fraud Probability</span>
                    <strong>
                      {Number(
                        result.fraud_probability_percent
                      ).toFixed(2)}%
                    </strong>
                  </div>

                  <div className="progress-track">
                    <div
                      className={`progress-fill ${
                        result.prediction === "FRAUD" ? "danger" : "safe"
                      }`}
                      style={{
                        width: `${Math.min(
                          100,
                          Math.max(0, result.fraud_probability_percent)
                        )}%`,
                      }}
                    ></div>
                  </div>
                </div>

                <div className="result-details">
                  <div>
                    <span>Transaction Type</span>
                    <strong>{result.transaction_type}</strong>
                  </div>
                  <div>
                    <span>Decision Threshold</span>
                    <strong>
                      {(result.threshold * 100).toFixed(2)}%
                    </strong>
                  </div>
                </div>

                <div className="result-disclaimer">
                  This is a machine learning prediction, not a confirmed
                  fraud determination.
                </div>
              </div>
            )}
          </div>
        </section>

        <section className="model-note">
          <div className="note-icon">ⓘ</div>
          <div>
            <h3>About this model</h3>
            <p>
              FinGuard AI uses a Logistic Regression model trained on
              pre-transaction features from the PaySim dataset. Its high
              recall comes with a substantial false-positive rate, so
              predictions should be reviewed rather than treated as
              confirmed fraud.
            </p>
          </div>
        </section>

        <footer className="footer">
          <span>© 2026 FinGuard AI</span>
          <span>AI-Powered Financial Security</span>
          <span>Built with React + FastAPI</span>
        </footer>
      </main>
    </div>
  );
}

export default App;

