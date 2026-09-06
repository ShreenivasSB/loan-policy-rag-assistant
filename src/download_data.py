"""
Download script for official Reserve Bank of India (RBI) loan and credit policy documents.
Fetches 5 real regulatory circulars covering digital lending, penal charges,
default loss guarantees (DLG/FLDG), consumer credit risk weights, and fair practices code.
"""

import os
import requests
from typing import Dict

RBI_POLICY_URLS: Dict[str, str] = {
    "rbi_digital_lending_guidelines_2022.pdf": (
        "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/GUIDELINESDIGITALLENDINGD55D854898234D3CA8085437877A1F70.PDF"
    ),
    "rbi_penal_charges_in_loan_accounts_2023.pdf": (
        "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/28MD5B777FE5EC0D47C5A376F87C31DA5C68.PDF"
    ),
    "rbi_default_loss_guarantee_dlg_2023.pdf": (
        "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/DLGGUIDELINES1CC04D368CDE40B8BDCB3A45C33A1AC0.PDF"
    ),
    "rbi_consumer_credit_risk_weights_2023.pdf": (
        "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/REGULATORYMEASURESD0F93F161A8A41E1BE75EF174F4B78EE.PDF"
    ),
    "rbi_fair_practices_code_lenders.pdf": (
        "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/68FPC060514.pdf"
    )
}

def download_policy_pdfs(dest_dir: str = "data/raw_pdfs") -> Dict[str, str]:
    os.makedirs(dest_dir, exist_ok=True)
    downloaded = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    
    print(f"[*] Downloading {len(RBI_POLICY_URLS)} official RBI policy PDFs to '{dest_dir}'...")
    for filename, url in RBI_POLICY_URLS.items():
        filepath = os.path.join(dest_dir, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 5000:
            print(f" [EXISTS] {filename} already exists ({os.path.getsize(filepath):,} bytes)")
            downloaded[filename] = filepath
            continue
            
        print(f" [GET] Fetching {filename}...")
        try:
            resp = requests.get(url.strip(), headers=headers, timeout=30)
            if resp.status_code == 200 and len(resp.content) > 1000:
                with open(filepath, "wb") as f:
                    f.write(resp.content)
                print(f" [OK] Saved {filename} ({len(resp.content):,} bytes)")
                downloaded[filename] = filepath
            else:
                print(f" [WARN] Status {resp.status_code}, content len {len(resp.content)} for {filename}")
        except Exception as err:
            print(f" [ERROR] Failed to download {filename}: {err}")
            
    return downloaded

if __name__ == "__main__":
    download_policy_pdfs()
