"""ISOM5160 Group 13 - Zscaler Edge URL Detection & CrowdStrike SOC Triage App.

Combines two Hugging Face pipelines:
1. Fine-tuned RoBERTa binary classifier (Benign vs. Malicious URL).
2. Pretrained RoBERTa-large-MNLI zero-shot classifier for SOC threat-type tagging.
"""

import os
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from transformers import Pipeline, pipeline

# Module-level constants
GROUP_ID = "Group 13"
COMPANY_NAME = "Zscaler, Inc. (www.zscaler.com/)"
SOC_INTEGRATION = "CrowdStrike Falcon SOC Triage Integration"
PIPELINE1_MODEL_ID = "dan204689/isom5160-group13-zscaler-url"
PIPELINE2_MODEL_ID = "roberta-large-mnli"

THREAT_LABELS: List[str] = ["phishing", "malware", "defacement"]
HYPOTHESIS_TEMPLATE = "This URL is a {} attack."
CONFIDENCE_THRESHOLD = 90.0
MAX_URL_CHARS = 512
MAX_BATCH_URLS = 25

ACTION_RULES: Dict[str, str] = {
    "benign": "Allow traffic at Zscaler Zero Trust edge; no SOC ticket required.",
    "phishing": "Block URL at edge; alert CrowdStrike SOC for credential-reset check.",
    "malware": "Block URL at edge; isolate endpoint and trigger Falcon malware scan.",
    "defacement": "Block URL at edge; notify web-integrity team for domain audit.",
}

BATCH_10_URLS = "\n".join(
    [
        "zscaler.com/products-and-solutions/zscaler-internet-access",
        "crowdstrike.com/en-us/platform/falcon-insight-xdr",
        "github.com/dannyyip2026/isom5160-group13-zscaler-soc",
        "https://docs.github.com/en/get-started/start-your-journey",
        "198.51.100.24/downloads/payload_dropper.exe",
        "paypal-security-verify-account.com/login/update.php",
        "city-news-archive.org/index.php?option=com_joomla&id=42",
        "free-pdf-converter-download.xyz/setup_installer.scr",
        "http://www.local-news-archive.net/deface_by_anonymous_team.html",
        "https://login.microsofttonline.com/common/oauth2/v2.0/authorize",
    ]
)

SAMPLE_PRESETS: Dict[str, str] = {
    "Select a sample URL (optional)...": "",
    "Example 1: Credential Phishing URL (Malicious)": (
        "login.paypal.com.account-check.me"
    ),
    "Example 2: Malware Payload Dropper URL (Malicious)": (
        "185.220.101.45/bin/trojan_loader_x86.exe"
    ),
    "Example 3: Website Defacement Path (Malicious)": (
        "www.example-portal.org/index.php?option=com_content&view=article"
    ),
    "Example 4: Normal Enterprise SaaS URL (Benign)": (
        "crowdstrike.com/en-us/solutions/ai-detection-and-response/"
    ),
    "Example 5: SOC Batch Triage (10 Mixed URLs)": BATCH_10_URLS,
}


def get_hf_token() -> Optional[str]:
    """Retrieve Hugging Face token from Streamlit secrets or environment."""
    env_token = os.getenv("HF_TOKEN")
    if env_token:
        return env_token
    try:
        secret_token = st.secrets.get("HF_TOKEN")
        if secret_token:
            return str(secret_token)
    except Exception:
        return None
    return None


@st.cache_resource
def load_pipelines() -> Tuple[Pipeline, Pipeline]:
    """Load both Hugging Face pipelines on CPU for Streamlit Cloud."""
    hf_token = get_hf_token()
    p1_detector = pipeline(
        task="text-classification",
        model=PIPELINE1_MODEL_ID,
        device="cpu",
        token=hf_token,
        model_kwargs={"low_cpu_mem_usage": False},
    )
    p2_tagger = pipeline(
        task="zero-shot-classification",
        model=PIPELINE2_MODEL_ID,
        device="cpu",
        token=hf_token,
        model_kwargs={"low_cpu_mem_usage": False},
    )
    return p1_detector, p2_tagger


def parse_url_lines(raw_text: str) -> Tuple[List[str], int]:
    """Clean, validate, and cap incoming URL lines before inference."""
    cleaned_urls: List[str] = []
    for line in raw_text.splitlines():
        item = line.strip()
        if not item:
            continue
        if len(item) > MAX_URL_CHARS:
            item = item[:MAX_URL_CHARS]
        cleaned_urls.append(item)

    skipped = max(0, len(cleaned_urls) - MAX_BATCH_URLS)
    return cleaned_urls[:MAX_BATCH_URLS], skipped


def evaluate_urls(
    urls: List[str],
    p1_detector: Pipeline,
    p2_tagger: Pipeline,
) -> pd.DataFrame:
    """Run Pipeline 1 and conditional Pipeline 2, returning a SOC table."""
    records: List[Dict[str, object]] = []

    for url in urls:
        p1_out = p1_detector(url, truncation=True, max_length=128)[0]
        verdict = str(p1_out.get("label", "Unknown"))
        det_conf = round(float(p1_out.get("score", 0.0)) * 100.0, 2)

        if verdict == "Malicious":
            p2_out = p2_tagger(
                url,
                candidate_labels=THREAT_LABELS,
                hypothesis_template=HYPOTHESIS_TEMPLATE,
            )
            top_threat = str(p2_out["labels"][0]).lower()
            tag_conf = round(float(p2_out["scores"][0]) * 100.0, 2)
            guidance = ACTION_RULES.get(
                top_threat,
                "Block at edge and escalate to CrowdStrike SOC analyst.",
            )
            review_flag = (
                "High Confidence"
                if det_conf >= CONFIDENCE_THRESHOLD
                else "Analyst Verify (<90%)"
            )
            threat_display = f"{top_threat.capitalize()} ({tag_conf:.1f}%)"
        else:
            threat_display = "None (Benign)"
            guidance = ACTION_RULES["benign"]
            review_flag = (
                "Auto-Allow"
                if det_conf >= CONFIDENCE_THRESHOLD
                else "Analyst Verify (<90%)"
            )

        records.append(
            {
                "URL": url,
                "Edge Verdict": verdict,
                "Detection Confidence (%)": det_conf,
                "Threat Category (Zero-Shot)": threat_display,
                "Triage Status": review_flag,
                "Recommended SOC Action": guidance,
            }
        )

    return pd.DataFrame(records)


def main() -> None:
    """Render the Zscaler Edge URL & CrowdStrike SOC Triage interface."""
    st.set_page_config(
        page_title="Zscaler Edge URL & SOC Triage",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Zscaler Edge Malicious URL Detection & SOC Triage")
    st.markdown(
        f"**{GROUP_ID}** | **Target Organization:** {COMPANY_NAME} | "
        f"**Workflow:** {SOC_INTEGRATION}"
    )
    st.caption(
        f"Pipeline 1 (Fine-Tuned): `{PIPELINE1_MODEL_ID}` | "
        f"Pipeline 2 (Zero-Shot): `{PIPELINE2_MODEL_ID}`"
    )

    st.info(
        "Academic Prototype Notice: Built for ISOM5160 (Fall 2026). "
        "Detections >= 90.0% confidence are prioritized for automated edge policy; "
        "lower-confidence predictions are flagged for SOC analyst verification."
    )

    preset = st.selectbox(
        "Load a sample URL preset (or enter custom URLs below):",
        options=list(SAMPLE_PRESETS.keys()),
    )

    raw_urls = st.text_area(
        "Enter one or more URLs to screen (one URL per line, up to 25 URLs):",
        value=SAMPLE_PRESETS[preset],
        height=140,
        placeholder="www.zscaler.com/\nhttps://secure-login-verify-bank.com/auth.php",
    )

    if st.button("Run Edge URL Triage", type="primary"):
        urls, skipped = parse_url_lines(raw_urls)
        if not urls:
            st.warning("Please enter at least one valid URL before running triage.")
            return

        if skipped > 0:
            st.warning(
                f"Input capped at {MAX_BATCH_URLS} URLs per batch ({skipped} extra lines skipped)."
            )

        try:
            with st.spinner("Loading Hugging Face pipelines and analyzing URLs..."):
                p1_clf, p2_zs = load_pipelines()
                results_df = evaluate_urls(urls, p1_clf, p2_zs)

            mal_count = int((results_df["Edge Verdict"] == "Malicious").sum())
            ben_count = int((results_df["Edge Verdict"] == "Benign").sum())

            col1, col2, col3 = st.columns(3)
            col1.metric("Total URLs Screened", len(results_df))
            col2.metric("Malicious Blocked", mal_count)
            col3.metric("Benign Allowed", ben_count)

            st.subheader("CrowdStrike SOC Triage Results")
            st.dataframe(results_df, use_container_width=True, hide_index=True)

            for _, row in results_df.iterrows():
                if row["Edge Verdict"] == "Malicious":
                    st.error(
                        f"**BLOCKED:** `{row['URL']}` — Classified as **Malicious** "
                        f"({row['Detection Confidence (%)']:.2f}% confidence), tagged as "
                        f"**{row['Threat Category (Zero-Shot)']}**. {row['Recommended SOC Action']}"
                    )
                else:
                    st.success(
                        f"**ALLOWED:** `{row['URL']}` — Classified as **Benign** "
                        f"({row['Detection Confidence (%)']:.2f}% confidence). {row['Recommended SOC Action']}"
                    )
        except Exception as exc:
            st.error(
                "An error occurred while running the Hugging Face pipelines. "
                f"Details: {exc}"
            )

    if "results_df" in st.session_state:
            results_df: pd.DataFrame = st.session_state["results_df"]
            mal_count = int((results_df["Edge Verdict"] == "Malicious").sum())
            ben_count = int((results_df["Edge Verdict"] == "Benign").sum())

            col1, col2, col3 = st.columns(3)
            col1.metric("Total URLs Screened", len(results_df))
            col2.metric("Malicious Blocked", mal_count)
            col3.metric("Benign Allowed", ben_count)

            st.subheader("CrowdStrike SOC Triage Results")

            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="📥 Download SOC Triage Report (CSV)",
                data=csv_bytes,
                file_name=f"zscaler_soc_triage_{timestamp}.csv",
                mime="text/csv",
            )

            st.dataframe(results_df, use_container_width=True, hide_index=True)

            for _, row in results_df.iterrows():
                if row["Edge Verdict"] == "Malicious":
                    st.error(
                        f"**BLOCKED:** `{row['URL']}` — Classified as **Malicious** "
                        f"({row['Detection Confidence (%)']:.2f}% confidence), tagged as "
                        f"**{row['Threat Category (Zero-Shot)']}**. {row['Recommended SOC Action']}"
                    )
                else:
                    st.success(
                        f"**ALLOWED:** `{row['URL']}` — Classified as **Benign** "
                        f"({row['Detection Confidence (%)']:.2f}% confidence). {row['Recommended SOC Action']}"
                    )

if __name__ == "__main__":
    main()
