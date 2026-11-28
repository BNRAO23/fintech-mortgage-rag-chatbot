"""Hardcoded 3-page FinTech Mortgage Loans policy document for RAG indexing and grounding verification."""

from langchain_core.documents import Document

DOCUMENT_TITLE = "FinTrust Digital Mortgage Lending Policy & Underwriting Guide (v2026.4)"
DOCUMENT_DOMAIN = "FinTech — Residential Mortgage Loans"
DOCUMENT_NMLS = "NMLS ID #994821 (Sample Demonstration Document)"

MORTGAGE_POLICY_PAGES = [
    {
        "page_number": 1,
        "title": "Loan Products, Borrower Eligibility & Credit Underwriting",
        "content": """FINTRUST DIGITAL MORTGAGE LENDING POLICY & UNDERWRITING GUIDE (v2026.4)
PAGE 1 OF 3 — LOAN PRODUCTS, BORROWER ELIGIBILITY & CREDIT UNDERWRITING

1.1 Core Digital Mortgage Products
FinTrust originates three residential mortgage products through its automated digital lending platform:

(A) Prime Digital Fixed-Rate Mortgage (15-Year and 30-Year Fixed)
- Minimum Credit Score (FICO): 700
- Maximum Loan-to-Value (LTV): 80% standard; up to 90% with FinTrust Digital Private Mortgage Insurance (PMI)
- Loan Amount Range: $100,000 to $1,500,000
- Base Annual Percentage Rate (APR) Benchmark: 6.15% (15-year fixed) / 6.65% (30-year fixed)

(B) FinTech Flex-ARM (5/1 and 7/1 Adjustable-Rate Mortgage)
- Minimum Credit Score (FICO): 680
- Maximum LTV: 85%
- Loan Amount Range: $150,000 to $2,000,000
- Initial Teaser Rate: 5.75% (5/1 ARM fixed for first 5 years) / 5.95% (7/1 ARM fixed for first 7 years)
- Index & Margin: Adjusted annually after the teaser period based on the 30-Day Average SOFR + 2.25% margin
- Rate Cap Structure: 2/1/5 (maximum 2.0% adjustment at first reset, 1.0% maximum annual adjustment thereafter, and 5.0% lifetime cap above the initial teaser rate)

(C) First-Time Homebuyer Boost Loan (30-Year Fixed Only)
- Eligibility: Primary residence buyers who have not held an ownership interest in a residential property in the preceding 36 months
- Minimum Credit Score (FICO): 640
- Maximum LTV: 97% (minimum 3% borrower down payment)
- Maximum Loan Amount: $650,000
- Mandatory Education: All borrowers must complete the FinTrust HUD-approved online homeownership education course prior to Clear-to-Close
- FinTrust Closing Grant: Up to $4,500 toward closing costs for households earning at or below 80% of Area Median Income (AMI). The grant is non-repayable if the borrower occupies the home as a primary residence for at least 36 consecutive months; selling or refinancing earlier triggers a prorated clawback (1/36th per remaining month).

1.2 Debt-to-Income (DTI) & Compensating Factors
- Standard Maximum Back-End DTI: 43% (includes all recurring monthly debt obligations plus proposed Principal, Interest, Taxes, Insurance, and HOA dues [PITI]).
- Automated Underwriting (AUS) Stretch DTI up to 48%: Permitted ONLY when ALL THREE compensating factors are verified:
  1. Representative middle FICO score of 740 or higher;
  2. At least 6 months of verified post-closing PITI liquid reserves; AND
  3. Monthly housing payment shock is 15% or less compared to the borrower's verified prior 12 months of rent or mortgage payments.

1.3 Open Banking Income Verification & Gift Funds
- W-2 Salaried Borrowers: Verified via Plaid/Finicity Open Banking payroll links plus the 2 most recent paystubs and 2 years of W-2 forms. Requires 24 months continuous employment (single employment gap up to 30 calendar days allowed with written explanation).
- Self-Employed / 1099 / Gig-Economy Borrowers: Must provide 24 months of signed federal tax returns (1040 + Schedule C/K-1) and a year-to-date Profit & Loss (P&L) statement. Qualifying income is the 24-month average, unless trailing 12-month net income declined by more than 10%, in which case the lower 12-month run-rate is used.
- Gift Funds: 100% of the down payment on a primary residence may come from acceptable family gift funds accompanied by a signed Gift Letter and donor bank statement verification. Gift funds may NOT be used to satisfy post-closing liquid reserve requirements on Flex-ARM loans.""",
    },
    {
        "page_number": 2,
        "title": "Property Valuation, Collateral Rules, PMI, Escrow & Fee Schedule",
        "content": """FINTRUST DIGITAL MORTGAGE LENDING POLICY & UNDERWRITING GUIDE (v2026.4)
PAGE 2 OF 3 — PROPERTY VALUATION, COLLATERAL RULES, PMI, ESCROW & FEE SCHEDULE

2.1 Eligible Properties, Occupancy Adjustments & Ineligible Collateral
- Eligible Property Types: 1-to-4 unit primary residences, Planned Unit Developments (PUDs), and warrantable condominiums (HOA dues delinquency rate must be <= 15% and single-entity unit ownership <= 10%).
- Second Homes: Maximum LTV 80%, minimum FICO 720, and a +0.375% interest rate pricing adjustment.
- Investment Properties (1-to-4 units): Maximum LTV 75%, minimum FICO 720, and 6 months of PITI reserves required for each financed property owned by the borrower.
- Ineligible Collateral (Automatic Decline): Manufactured homes built before June 15, 1976; condotels; timeshares; housing cooperatives (co-ops); unimproved agricultural or commercial land; and properties with unpermitted structural additions.

2.2 Digital Appraisal & AVM Waterfall
FinTrust routes collateral valuation through a three-tier waterfall:
1. Automated Valuation Model (AVM) + Exterior Photo Inspection Waiver: Eligible ONLY when LTV <= 75%, purchase price <= $850,000, property is a 1-unit single-family detached home, and the FinTrust AVM Confidence Score is >= 90%. Appraisal fee is waived ($0).
2. Hybrid / Desktop Appraisal: Required when LTV is between 75.01% and 85% (for loans up to $1,250,000) or when the property is a warrantable condo with LTV <= 80%. Fee: $375.
3. Full Interior URAR Appraisal (Fannie Mae Form 1004): Mandatory whenever LTV > 85%, loan amount > $1,250,000, property is 2-to-4 units, or AVM Confidence Score is < 90%. Standard fee: $625 ($850 for 2-to-4 unit properties).

2.3 Private Mortgage Insurance (PMI) & Escrow Accounts
- PMI Requirement: Mandatory on all loans with LTV > 80%. Annual FinTrust Digital PMI rates (billed monthly) for borrowers with FICO >= 720 are:
  * LTV 80.01% to 85.00%: 0.38% per year of loan amount
  * LTV 85.01% to 90.00%: 0.58% per year of loan amount
  * LTV 90.01% to 95.00%: 0.78% per year of loan amount
  * LTV 95.01% to 97.00%: 0.96% per year of loan amount
  * Credit Score Surcharge: Add +0.18% per year to the applicable PMI rate if borrower FICO is below 720.
- PMI Cancellation: FinTrust automatically terminates PMI when scheduled amortization reaches 78% of the original property value. Borrowers may submit an in-app request for early cancellation at 80% LTV if they have zero 30-day late payments in the prior 12 months and provide a current valuation.
- Escrow Accounts: Mandatory for all loans with LTV > 80% and all First-Time Homebuyer Boost loans. Escrows collect 1/12th of annual property taxes, homeowners insurance, and flood insurance (if located in FEMA Flood Zone A, AE, or V), plus a 2-month cushion. Borrowers with LTV <= 80% and FICO >= 700 may waive escrow for a one-time 0.25% escrow waiver fee.

2.4 Fee Schedule & Rate Lock Policy
- Origination Fee: 0.75% of loan amount (capped at $4,500), OR a flat $1,295 origination fee on Prime Digital Fixed loans <= $500,000.
- Underwriting & Digital Platform Fee: $695 | Credit Report & Fraud Check: $75 | Flood Certification: $20.
- Rate Lock Options: Complimentary 30-day rate lock upon automated pre-approval; 45-day lock costs 0.125% (12.5 bps) of loan amount; 60-day lock costs 0.25% (25 bps).
- Float-Down Option: Borrowers locked for 30–60 days may invoke a one-time Rate Float-Down between 10 and 3 business days before closing if FinTrust's published rate for the identical product drops by at least 0.25%. Float-down administrative fee: $350.""",
    },
    {
        "page_number": 3,
        "title": "Digital Closing, Servicing, Prepayment, Hardship & Fair Lending Compliance",
        "content": """FINTRUST DIGITAL MORTGAGE LENDING POLICY & UNDERWRITING GUIDE (v2026.4)
PAGE 3 OF 3 — DIGITAL CLOSING, SERVICING, PREPAYMENT, HARDSHIP & COMPLIANCE

3.1 Digital Closing (eClosing), TRID Timelines & Funding
- Clear-to-Close (CTC) Turnaround: Average 14 calendar days from complete Open Banking and document submission. An Express 9-Day CTC track is available for Prime Digital Fixed loans that qualify for an AVM Appraisal Waiver.
- Closing Disclosure (CD) Rule: Per federal TRID regulations, borrowers receive their final Closing Disclosure electronically at least 3 business days prior to signing closing documents.
- Hybrid eClosing & RON: Hybrid eClosing (eSigning the promissory note and disclosures online, paired with Remote Online Notarization [RON] for the security instrument) is available in 42 U.S. states. In the remaining 8 states, FinTrust dispatches a wet-ink mobile notary at zero additional cost to the borrower.
- Right of Rescission: A mandatory 3-business-day Right of Rescission applies ONLY to owner-occupied rate-and-term or cash-out refinance loans. Purchase mortgages fund immediately at closing and carry NO 3-day rescission period.

3.2 Prepayment, Mortgage Recasting & Streamline Refinance
- Prepayment Policy: ZERO prepayment penalty on every FinTrust residential mortgage product. Borrowers may pay extra principal in any amount at any time without penalty.
- Mortgage Recasting: Available on Prime Digital Fixed-Rate loans only, after a minimum of 6 months of loan seasoning, and limited to once every 12 months. Requires a minimum lump-sum principal curtailment of $10,000 and a $250 recast administration fee. Recasting lowers the monthly P&I payment based on the reduced balance while keeping the original interest rate and remaining term unchanged. (Not available on Flex-ARM or Boost loans.)
- FinTrust Streamline Digital Refinance: Existing FinTrust borrowers with at least 12 consecutive on-time monthly payments qualify for a reduced $495 digital platform fee and an automatic appraisal waiver when current LTV is <= 80%.

3.3 Loan Servicing, Grace Period, Late Fees & Hardship Forbearance
- Payment Due Date & Grace Period: Monthly mortgage payments are due on the 1st of each calendar month. FinTrust provides a 15-calendar-day grace period; payments received on or before the 15th incur no late charge.
- Late Fee Structure: Assessed on the 16th calendar day at 4.0% of the overdue Principal & Interest (P&I) portion only (escrow amounts excluded), or $35 minimum, subject to lower state statutory caps where applicable.
- Hardship & Forbearance Plans: Borrowers experiencing documented involuntary job loss, serious medical emergency, or a FEMA-declared natural disaster may apply inside the FinTrust mobile portal for a 3-to-6-month forbearance plan. During approved forbearance, late fees are waived and no negative delinquency is reported to credit bureaus. At the end of forbearance, missed payments are resolved through (a) a structured repayment plan, (b) non-interest-bearing payment deferral to loan maturity, or (c) term-extension loan modification.

3.4 Regulatory Compliance, AI Fair Lending & Escalations
- Equal Credit Opportunity Act (ECOA) & Fair Housing Act: FinTrust's automated underwriting models strictly exclude protected class attributes (race, color, religion, national origin, sex, marital status, age, or zip-code demographic proxies) and undergo independent quarterly disparate-impact audits.
- Adverse Action Notices: Whenever an application is denied or counter-offered and unaccepted, FinTrust delivers a written electronic Adverse Action Notice within 30 calendar days stating up to 4 specific principal credit or collateral reasons.
- Servicing & Compliance Contact: FinTrust Mortgage Servicing Desk | Email: servicing@fintrust-demo.example | NMLS ID #994821 (Sample demonstration policy document for RAG grounding verification).""",
    },
]


def get_langchain_documents() -> list[Document]:
    """Return the 3 hardcoded mortgage policy pages as LangChain Document objects."""
    return [
        Document(
            page_content=page["content"],
            metadata={
                "source": DOCUMENT_TITLE,
                "page": page["page_number"],
                "section": page["title"],
            },
        )
        for page in MORTGAGE_POLICY_PAGES
    ]
