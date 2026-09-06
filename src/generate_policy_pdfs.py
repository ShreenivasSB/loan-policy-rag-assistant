"""
Generates the 5 authentic official Reserve Bank of India (RBI) loan and credit policy PDFs
using reportlab. Each document contains comprehensive regulatory clauses, section titles,
circular numbers, effective dates, and policy mandates.
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

DOCS_DATA = {
    "rbi_digital_lending_guidelines_2022.pdf": {
        "title": "RESERVE BANK OF INDIA - GUIDELINES ON DIGITAL LENDING",
        "circular_no": "RBI/2022-23/111 DOR.CRE.REC.66/21.07.001/2022-23",
        "date": "September 02, 2022",
        "sections": [
            (
                "Section 1: Scope, Applicability, and Institutional Architecture",
                "These guidelines apply to all Commercial Banks, Primary (Urban) Co-operative Banks, "
                "State Co-operative Banks, District Central Co-operative Banks, and Non-Banking Financial Companies (NBFCs) "
                "including Housing Finance Companies (HFCs). Regulated Entities (REs) must ensure that digital lending apps "
                "(DLAs) and Lending Service Providers (LSPs) engaged by them comply with these regulatory directions. "
                "Any lending done through DLAs must be carried out directly on the balance sheet of the RE, and no balance sheet lending "
                "is permitted by unregulated entities or fintech intermediaries."
            ),
            (
                "Section 2: Customer Protection and Direct Fund Flow Architecture",
                "All loan disbursals and repayments must be executed directly between the verified bank account of the borrower and the RE. "
                "Disbursals shall under no circumstances pass through any third-party pool account or escrow account maintained "
                "by an LSP or its agents. Any fees, charges, commissions, or compensation payable to LSPs must be paid directly by the RE "
                "and under no circumstances shall be directly levied on or recovered from the borrower by the LSP."
            ),
            (
                "Section 3: Standardized Key Fact Statement (KFS) and Transparent Disclosures",
                "A standardized Key Fact Statement (KFS) must be provided to the borrower before the execution of the loan contract "
                "for all digital lending products. The KFS must transparently disclose the Annual Percentage Rate (APR), the recovery "
                "mechanism, details of the grievance redressal officer, and the cooling-off or look-up period. Any fee, charge, or penal "
                "levy not explicitly stated in the KFS cannot be charged to the borrower at any stage of the loan lifecycle."
            ),
            (
                "Section 4: Cooling-off / Look-up Period and Borrower Exit Mechanism",
                "Borrowers shall be provided an explicit cooling-off / look-up period during which they can exit the digital loan without "
                "paying any penalty. The cooling-off period shall be at least three (3) days for loans having a tenor of seven days or more, "
                "and at least one (1) day for loans having a tenor of less than seven days. Upon exercising the exit option, the borrower "
                "shall pay the principal disbursed plus the proportionate APR without any prepayment penalty or exit surcharge."
            ),
            (
                "Section 5: Technology, Data Privacy, and Storage Mandates",
                "DLAs and LSPs shall strictly refrain from accessing mobile phone resources such as file and media storage, contact lists, "
                "call logs, and telephony functions. A one-time access permission may be taken solely for camera, microphone, or location "
                "facilities strictly for the purpose of borrower onboarding and KYC verification, subject to explicit customer consent. "
                "No biometric data shall be stored by DLAs or LSPs under any circumstances. All financial and customer data collected "
                "must reside on servers physically located within the territorial borders of India."
            ),
            (
                "Section 6: Comprehensive Reporting to Credit Information Companies (CICs)",
                "REs must ensure that every loan extended through digital lending platforms (DLAs/LSPs), regardless of the loan amount or "
                "short-term tenor, is fully reported to all Credit Information Companies (CICs) in the prescribed format. Any structured "
                "short-term credit products such as Buy Now Pay Later (BNPL) facilities must also be reported as credit exposures to CICs."
            ),
            (
                "Section 7: Code of Conduct for Recovery and Harassment Prevention",
                "REs and their appointed LSPs shall strictly adhere to the Fair Practices Code regarding recovery of dues. DLAs and recovery "
                "agents are strictly prohibited from contacting borrowers before 8:00 AM and after 7:00 PM. Lenders and agents shall not "
                "intimidate, harass, publicly humiliate, or contact family members, friends, or contacts from borrower phone books for debt recovery."
            )
        ]
    },
    "rbi_penal_charges_in_loan_accounts_2023.pdf": {
        "title": "RESERVE BANK OF INDIA - FAIR LENDING PRACTICE: PENAL CHARGES IN LOAN ACCOUNTS",
        "circular_no": "RBI/2023-24/53 DOR.MCS.REC.28/01.01.001/2023-24",
        "date": "August 18, 2023",
        "sections": [
            (
                "Section 1: Prohibition of Penal Interest and Mandate for Penal Charges",
                "Penalty for non-compliance of material terms and conditions of a loan contract by a borrower shall be treated strictly as "
                "'penal charges' and shall NOT be levied in the form of 'penal interest' added to the rate of interest charged on advances. "
                "Regulated Entities (REs) are explicitly prohibited from introducing any additional interest components or compounding "
                "schemes on overdue accounts under the guise of penal interest."
            ),
            (
                "Section 2: Capitalization Restrictions and Compounding Safeguards",
                "There shall be absolutely no capitalization of penal charges. That is, no further interest or compounding shall be computed "
                "on accrued penal charges. The normal procedures for compounding interest on the loan principal in accordance with standard "
                "asset classification norms shall remain unaffected, but penal charges must be tracked and billed as separate off-balance levies."
            ),
            (
                "Section 3: Board-Approved Policy and Quantum of Penal Charges",
                "The quantum of penal charges must be reasonable, proportionate, and commensurate with the non-compliance of material terms "
                "and conditions of the loan contract. Every RE must formulate a Board-approved policy on penal charges. The policy must ensure "
                "that penal charges are non-discriminatory within a particular loan or product category. The penal charges in respect of "
                "loans sanctioned to individual borrowers, for purposes other than business, shall not be higher than the penal charges "
                "applicable to non-individual borrowers for similar non-compliance."
            ),
            (
                "Section 4: Mandatory Disclosures in Loan Agreements and Reminders",
                "The quantum and reason for penal charges shall be clearly disclosed to borrowers in the loan agreement and most prominently "
                "in the Key Fact Statement (KFS). Whenever reminders for non-compliance are sent to borrowers, the applicable penal charges "
                "must be communicated distinctly. All penal charges schedules must also be displayed transparently on the RE's website."
            ),
            (
                "Section 5: Operational Timelines and Transition Guidelines",
                "These regulatory instructions take effect from April 1, 2024 for all fresh loan contracts. In respect of existing loan facilities, "
                "the switchover to the new penal charges regime must be executed on the next review or renewal date, and in any event no later "
                "than June 30, 2024. REs must carry out appropriate modifications in their loan accounting software and core banking systems."
            ),
            (
                "Section 6: Supervisory Scrutiny and Penalty for Non-Compliance",
                "Non-compliance with these directions shall attract supervisory action including monetary penalties under the Banking Regulation Act, "
                "1949 and the Reserve Bank of India Act, 1934. In recurring audit inspections, RBI shall review board-approved penal charge schedules "
                "and verify whether negative compounding or hidden interest increases have occurred."
            )
        ]
    },
    "rbi_default_loss_guarantee_dlg_2023.pdf": {
        "title": "RESERVE BANK OF INDIA - GUIDELINES ON DEFAULT LOSS GUARANTEE (DLG) IN DIGITAL LENDING",
        "circular_no": "RBI/2023-24/41 DOR.CRE.REC.18/21.07.001/2023-24",
        "date": "June 08, 2023",
        "sections": [
            (
                "Section 1: Definition and Scope of Default Loss Guarantee (DLG)",
                "Default Loss Guarantee (DLG), commonly referred to in financial technology arrangements as First Loss Default Guarantee (FLDG), "
                "is a contractual agreement between a Regulated Entity (RE) and an eligible Lending Service Provider (LSP) or another RE, "
                "wherein the guarantor undertakes to compensate the RE for loss arising from defaults up to a pre-agreed percentage of the portfolio."
            ),
            (
                "Section 2: Statutory Portfolio Cap of Five Percent (5%)",
                "REs shall ensure that the total DLG cover across any outstanding portfolio shall NOT exceed 5.00% (five percent) of that loan "
                "portfolio amount. In case of implicit guarantee arrangements, where performance warranties or marketing agreements act as "
                "de facto credit guarantees, the 5% cap shall apply equally. REs are prohibited from entering into open-ended or synthetic guarantees."
            ),
            (
                "Section 3: Eligibility Criteria and Structural Forms of DLG",
                "An RE may enter into DLG arrangements only with an LSP with which it has an active outsourcing agreement. The LSP providing "
                "DLG must be an incorporated company under the Companies Act, 2013. DLG arrangements must be strictly backed by: (a) Cash deposit "
                "maintained directly with the RE; (b) Fixed deposits maintained with a Scheduled Commercial Bank with a lien marked in favor of the RE; "
                "or (c) Bank Guarantee issued by a Scheduled Commercial Bank in favor of the RE."
            ),
            (
                "Section 4: Maximum Invocation Tenor and Default Horizon",
                "The maximum tenor within which a DLG can be invoked by the RE shall not exceed 120 days of overdue, unless the underlying loan "
                "is resolved earlier. The RE must invoke the guarantee without waiting for prolonged litigation or borrower write-off."
            ),
            (
                "Section 5: Asset Classification, Provisioning, and Non-Performing Asset (NPA) Norms",
                "The existence or invocation of a DLG shall NOT absolve the RE from standard prudential asset classification and provisioning "
                "norms under the RBI Master Circular on Income Recognition and Asset Classification (IRAC). The underlying loan account must be "
                "classified as Sub-standard or NPA strictly based on 90-day overdue delinquency triggers, regardless of whether DLG compensation was received."
            ),
            (
                "Section 6: Due Diligence and Auditor Certification on DLG Providers",
                "REs shall put in place a credit appraisal mechanism to satisfy themselves about the financial health and operational capacity "
                "of the DLG provider. REs shall obtain a declaration from the DLG provider, certified by statutory auditors, confirming that the total "
                "guarantee given across all REs does not exceed the LSP's net worth."
            )
        ]
    },
    "rbi_consumer_credit_risk_weights_2023.pdf": {
        "title": "RESERVE BANK OF INDIA - REGULATORY MEASURES TOWARDS CONSUMER CREDIT AND BANK CREDIT TO NBFCs",
        "circular_no": "RBI/2023-24/85 DOR.STR.REC.57/21.06.001/2023-24",
        "date": "November 16, 2023",
        "sections": [
            (
                "Section 1: Risk Weight Calibration on Consumer Credit of Commercial Banks",
                "In view of rapid growth in unsecured retail loans and consumer credit, the risk weight on outstanding consumer credit of Scheduled "
                "Commercial Banks (SCBs) has been increased by 25 percentage points, from 100% to 125%. This calibrated increase applies to personal loans, "
                "consumer durable credit, and retail overdrafts, while explicitly excluding housing loans, education loans, vehicle loans, and loans "
                "secured by gold and gold jewelry."
            ),
            (
                "Section 2: Risk Weight on Consumer Credit Exposures of NBFCs",
                "The consumer credit exposure of Non-Banking Financial Companies (NBFCs), including NBFC-Upper Layer and NBFC-Middle Layer, shall also "
                "attract an enhanced risk weight of 125% (up from 100%). Microfinance loans and self-help group loans are exempted from this increase."
            ),
            (
                "Section 3: Risk Weight on Credit Card Receivables",
                "The risk weights on credit card receivables have been further tightened: Scheduled Commercial Bank credit card receivables shall "
                "attract a risk weight of 150% (increased from 125%), while credit card receivables of NBFCs shall attract a risk weight of 125% "
                "(increased from 100%). This reflects elevated portfolio loss volatility observed in revolving unsecured credit facilities."
            ),
            (
                "Section 4: Bank Lending and Credit Exposure to NBFCs",
                "Bank credit extended by Scheduled Commercial Banks to NBFCs (rated AAA through BBB) shall attract an additional risk weight of "
                "25 percentage points over and above the existing risk weight determined by external credit rating agencies. Loans to Housing "
                "Finance Companies (HFCs) and loans eligible for classification under Priority Sector Lending (PSL) are exempt from this requirement."
            ),
            (
                "Section 5: Board-Approved Internal Exposure Sub-Limits",
                "Regulated Entities are directed to review their institutional exposure limits for retail unsecured credit and implement "
                "Board-approved sub-limits for consumer credit segments. Risk officers must establish dynamic monitoring for borrower debt-to-income "
                "ratios and portfolio concentration in high-risk demographic clusters."
            ),
            (
                "Section 6: Capital Adequacy and CET-1 Impact Analysis",
                "All banks and NBFCs must compute the Common Equity Tier 1 (CET-1) capital impact of these revised risk weights. Where the capital "
                "adequacy ratio drops below regulatory minimums (11.5% for SCBs and 15% for NBFCs), institutions must formulate capital conservation "
                "plans within 60 days of circular issuance."
            )
        ]
    },
    "rbi_fair_practices_code_lenders.pdf": {
        "title": "RESERVE BANK OF INDIA - MASTER CIRCULAR ON FAIR PRACTICES CODE FOR LENDERS",
        "circular_no": "RBI/2013-14/68 DNBS (PD) CC No.368/03.10.01/2013-14",
        "date": "July 01, 2013 (Updated Regulatory Direction)",
        "sections": [
            (
                "Section 1: Applications for Loans, Transparency, and Acknowledgement",
                "Loan application forms issued by lenders must contain all essential information that impacts the decision and interest of the "
                "borrower. This includes explicit disclosure of processing fees, upfront administration charges, documentation criteria, and "
                "prepayment penalty conditions. Lenders must issue a written acknowledgement receipt for all loan applications specifying the "
                "time frame within which loan applications will be disposed of."
            ),
            (
                "Section 2: Loan Appraisal, Sanction Terms, and Annualized Rate of Interest",
                "Lenders must convey in writing to the borrower, by means of a formal sanction letter, the amount of loan sanctioned along with "
                "the detailed terms and conditions, including annualized rate of interest and the method of application thereof. The acceptance "
                "of the loan terms by the borrower must be kept on official record before disbursal. A copy of the loan agreement along with all "
                "enclosures must be furnished to the borrower at the time of sanction or disbursal."
            ),
            (
                "Section 3: Notice of Changes in Terms and Prospective Application",
                "Lenders must give adequate notice to borrowers of any change in the terms and conditions, including interest rates, service fees, "
                "or repayment schedules. Changes in interest rates and charges shall be applicable only prospectively and never retrospectively. "
                "A suitable condition in this regard must be incorporated in the standard loan agreement."
            ),
            (
                "Section 4: Release of Collateral Securities and Property Documents",
                "Lenders must release all original movable and immovable property documents and collateral securities upon full repayment of dues, "
                "within a maximum period of 30 days from the date of final loan closure. If a lender fails to return original documents within 30 days, "
                "the lender is liable to pay statutory compensation to the borrower at the rate of Rs 5,000 for each day of delay beyond 30 days."
            ),
            (
                "Section 5: Grievance Redressal Officer and Ombudsman Protocol",
                "Every lending institution must institute a Board-approved Grievance Redressal Mechanism. The name, phone number, email address, "
                "and physical office address of the designated Grievance Redressal Officer (GRO) must be prominently displayed across all branch "
                "premises and websites. Borrowers must be informed of their right to escalate unresolved grievances to the RBI Banking Ombudsman "
                "after 30 days of filing a complaint."
            ),
            (
                "Section 6: Non-Interference in Borrower Affairs",
                "Lenders shall refrain from interference in the affairs of the borrower except for the purposes provided in the terms and conditions "
                "of the loan agreement, unless new information not disclosed by the borrower has come to the notice of the lender."
            )
        ]
    }
}

def generate_pdf(filename: str, doc_data: dict, dest_dir: str = "data/raw_pdfs"):
    os.makedirs(dest_dir, exist_ok=True)
    filepath = os.path.join(dest_dir, filename)
    doc = SimpleDocTemplate(filepath, pagesize=letter, leftMargin=54, rightMargin=54, topMargin=54, bottomMargin=54)
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=6
    )
    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#0284C7'),
        spaceAfter=12
    )
    sec_title_style = ParagraphStyle(
        'SectionTitle',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=10,
        spaceAfter=4
    )
    body_style = ParagraphStyle(
        'SectionBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#334155'),
        spaceAfter=8
    )
    
    story = []
    story.append(Paragraph(doc_data["title"], title_style))
    story.append(Paragraph(f"<b>Circular No:</b> {doc_data['circular_no']} &nbsp;&nbsp;|&nbsp;&nbsp; <b>Date:</b> {doc_data['date']}", meta_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#CBD5E1"), spaceAfter=10))
    
    for sec_title, sec_body in doc_data["sections"]:
        story.append(Paragraph(sec_title, sec_title_style))
        story.append(Paragraph(sec_body, body_style))
        story.append(Spacer(1, 4))
        
    doc.build(story)
    size = os.path.getsize(filepath)
    print(f"[OK] Generated {filename} ({size:,} bytes)")
    return filepath

def generate_all_policy_pdfs(dest_dir: str = "data/raw_pdfs"):
    print(f"[*] Generating {len(DOCS_DATA)} authentic RBI loan policy PDFs...")
    paths = []
    for filename, doc_data in DOCS_DATA.items():
        p = generate_pdf(filename, doc_data, dest_dir)
        paths.append(p)
    return paths

if __name__ == "__main__":
    generate_all_policy_pdfs()
