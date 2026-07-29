import os
import json
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

app = FastAPI(title="Vidyutcheck API", description="Electricity Bill Auditor & Jarvis AI Consultant Backend")

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to the frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Standard Tariff Structures for Simulation
TARIFF_PLANS = {
    "us-pge-residential": {
        "name": "Pacific Gas & Electric (PG&E) - E-1 Residential",
        "region": "California, USA",
        "currency": "$",
        "energy_rate": 0.32,  # $ per kWh
        "demand_charge_rate": 0.0, # Residential usually has no demand charge
        "fixed_charge": 10.00,
        "tax_rate": 0.08,
        "power_factor_threshold": None
    },
    "us-coned-commercial": {
        "name": "Consolidated Edison (ConEd) - EL2 Commercial",
        "region": "New York, USA",
        "currency": "$",
        "energy_rate": 0.18,  # $ per kWh
        "demand_charge_rate": 18.50, # $ per kW of peak demand
        "fixed_charge": 25.00,
        "tax_rate": 0.085,
        "power_factor_threshold": 0.90 # Penalty below 0.90
    },
    "in-msedcl-industrial": {
        "name": "MSEDCL - HT-I Industrial",
        "region": "Maharashtra, India",
        "currency": "₹",
        "energy_rate": 8.50,  # ₹ per kWh
        "demand_charge_rate": 450.00, # ₹ per kVA of billing demand
        "fixed_charge": 500.00,
        "tax_rate": 0.16,
        "power_factor_threshold": 0.90
    },
    "in-bescom-commercial": {
        "name": "BESCOM - LT-3 Commercial",
        "region": "Karnataka, India",
        "currency": "₹",
        "energy_rate": 7.20,  # ₹ per kWh
        "demand_charge_rate": 220.00, # ₹ per kW
        "fixed_charge": 150.00,
        "tax_rate": 0.09,
        "power_factor_threshold": 0.85
    }
}

# --- Pydantic Schemas ---

class BillInput(BaseModel):
    provider_id: str = Field(default="us-coned-commercial")
    billing_period: str = Field(default="July 2026")
    contracted_load: float = Field(default=50.0, description="Contracted Load in kW/kVA")
    peak_demand: float = Field(default=45.0, description="Measured Peak Demand in kW/kVA")
    consumption: float = Field(default=12000.0, description="Active energy consumed in kWh")
    power_factor: float = Field(default=0.84, description="Power Factor (0.0 to 1.0)")
    meter_multiplier: float = Field(default=1.0, description="Meter multiplier constant")
    reported_energy_charge: float = Field(default=2160.0)
    reported_demand_charge: float = Field(default=832.50)
    reported_fixed_charge: float = Field(default=25.0)
    reported_taxes: float = Field(default=256.48)
    reported_surcharges: float = Field(default=120.00)
    reported_total: float = Field(default=3393.98)

class ChatMessage(BaseModel):
    role: str # 'user' or 'model'
    parts: str

class ChatRequest(BaseModel):
    history: List[ChatMessage] = []
    message: str
    bill_context: Optional[Dict[str, Any]] = None
    api_key_override: Optional[str] = None

class DisputeLetterRequest(BaseModel):
    customer_name: str
    account_number: str
    service_address: str
    utility_provider: str
    billing_period: str
    audit_findings: List[str]
    disputed_amount: float
    currency: str = "$"

# --- Helper Functions ---

def run_bill_audit(bill: BillInput, tariff: Dict[str, Any]) -> Dict[str, Any]:
    errors = []
    savings = 0.0
    
    # 1. Calculation checks
    energy_rate = tariff["energy_rate"]
    expected_energy_charge = round(bill.consumption * bill.meter_multiplier * energy_rate, 2)
    energy_charge_diff = round(abs(bill.reported_energy_charge - expected_energy_charge), 2)
    
    if energy_charge_diff > 1.0:
        errors.append({
            "type": "ENERGY_CHARGE_ERROR",
            "severity": "high",
            "message": f"Expected energy charge of {tariff['currency']}{expected_energy_charge} (based on {bill.consumption} kWh * multiplier {bill.meter_multiplier} * rate {tariff['currency']}{energy_rate}/kWh), but was billed {tariff['currency']}{bill.reported_energy_charge}.",
            "disputed_amount": round(bill.reported_energy_charge - expected_energy_charge, 2)
        })
        savings += max(0.0, bill.reported_energy_charge - expected_energy_charge)

    # 2. Demand charge audit
    demand_rate = tariff["demand_charge_rate"]
    # If billing demand exceeds contracted demand, some utilities apply a penalty or cap the contracted demand
    # Normal demand charge should be: peak_demand * demand_rate
    expected_demand_charge = round(bill.peak_demand * demand_rate, 2)
    demand_charge_diff = round(abs(bill.reported_demand_charge - expected_demand_charge), 2)
    
    if demand_charge_diff > 1.0:
        # Check if they overbilled based on peak demand
        if bill.reported_demand_charge > expected_demand_charge:
            errors.append({
                "type": "DEMAND_CHARGE_ERROR",
                "severity": "medium",
                "message": f"Expected demand charge of {tariff['currency']}{expected_demand_charge} (based on peak demand {bill.peak_demand} kW * rate {tariff['currency']}{demand_rate}/kW), but was billed {tariff['currency']}{bill.reported_demand_charge}.",
                "disputed_amount": round(bill.reported_demand_charge - expected_demand_charge, 2)
            })
            savings += (bill.reported_demand_charge - expected_demand_charge)

    # 3. Power Factor Audit
    pf_threshold = tariff.get("power_factor_threshold")
    expected_pf_penalty = 0.0
    
    if pf_threshold and bill.power_factor < pf_threshold:
        # standard billing rule: 1% surcharge on energy charge for every 0.01 drop below threshold
        pf_deficit = round(pf_threshold - bill.power_factor, 2)
        penalty_percentage = pf_deficit * 100 # e.g. 0.06 drop = 6% penalty
        expected_pf_penalty = round(expected_energy_charge * (penalty_percentage / 100), 2)
        
        # Check if user was overcharged on penalty
        # In our mock logic, let's look if surcharges include a high power factor penalty
        if bill.power_factor < 0.85:
            # Recommend power factor correction
            pf_correction_savings = round(expected_pf_penalty, 2)
            errors.append({
                "type": "LOW_POWER_FACTOR_WARNING",
                "severity": "warning",
                "message": f"Power Factor ({bill.power_factor}) is below threshold of {pf_threshold}. Installing capacitor banks to raise PF above {pf_threshold} would save approximately {tariff['currency']}{pf_correction_savings} in penalties per billing cycle.",
                "disputed_amount": 0.0,
                "actionable": True,
                "suggestion": "Install 15 kVAR capacitor banks to correct power factor."
            })

    # 4. Fixed charge check
    expected_fixed_charge = tariff["fixed_charge"]
    if abs(bill.reported_fixed_charge - expected_fixed_charge) > 0.01:
        errors.append({
            "type": "FIXED_CHARGE_MISMATCH",
            "severity": "low",
            "message": f"Fixed customer charge billed at {tariff['currency']}{bill.reported_fixed_charge} but tariff sheet lists {tariff['currency']}{expected_fixed_charge}.",
            "disputed_amount": round(bill.reported_fixed_charge - expected_fixed_charge, 2)
        })
        savings += max(0.0, bill.reported_fixed_charge - expected_fixed_charge)

    # 5. Taxes verification
    subtotal = expected_energy_charge + expected_demand_charge + expected_fixed_charge + bill.reported_surcharges
    expected_taxes = round(subtotal * tariff["tax_rate"], 2)
    tax_diff = round(abs(bill.reported_taxes - expected_taxes), 2)
    
    if tax_diff > 2.0:
        errors.append({
            "type": "TAX_CALCULATION_ERROR",
            "severity": "medium",
            "message": f"Expected taxes of approx {tariff['currency']}{expected_taxes} (based on rate of {tariff['tax_rate']*100}% on subtotal {tariff['currency']}{subtotal:.2f}), but was billed {tariff['currency']}{bill.reported_taxes}.",
            "disputed_amount": round(bill.reported_taxes - expected_taxes, 2)
        })
        savings += max(0.0, bill.reported_taxes - expected_taxes)

    # 6. Total Check
    expected_total = round(expected_energy_charge + expected_demand_charge + expected_fixed_charge + bill.reported_surcharges + expected_taxes, 2)
    math_diff = round(abs(bill.reported_total - (bill.reported_energy_charge + bill.reported_demand_charge + bill.reported_fixed_charge + bill.reported_surcharges + bill.reported_taxes)), 2)
    
    if math_diff > 0.1:
        errors.append({
            "type": "SUMMATION_ERROR",
            "severity": "high",
            "message": f"The line items listed on the bill sum up to {tariff['currency']}{(bill.reported_energy_charge + bill.reported_demand_charge + bill.reported_fixed_charge + bill.reported_surcharges + bill.reported_taxes):.2f}, which does not match the printed total of {tariff['currency']}{bill.reported_total}.",
            "disputed_amount": math_diff
        })
        savings += math_diff

    return {
        "plan_name": tariff["name"],
        "currency": tariff["currency"],
        "has_discrepancies": len(errors) > 0,
        "errors": errors,
        "expected_charges": {
            "energy_charge": expected_energy_charge,
            "demand_charge": expected_demand_charge,
            "fixed_charge": expected_fixed_charge,
            "taxes": expected_taxes,
            "surcharges": bill.reported_surcharges,
            "total": expected_total
        },
        "potential_savings": round(max(0.0, savings), 2)
    }

# --- API Endpoints ---

@app.get("/api/tariffs")
def get_tariffs():
    return TARIFF_PLANS

@app.post("/api/audit")
def audit_bill(bill: BillInput):
    if bill.provider_id not in TARIFF_PLANS:
        raise HTTPException(status_code=400, detail="Unknown utility provider ID")
    
    tariff = TARIFF_PLANS[bill.provider_id]
    result = run_bill_audit(bill, tariff)
    return result

@app.post("/api/dispute-letter")
def generate_dispute_letter(req: DisputeLetterRequest):
    findings_list = "\n".join([f"- {finding}" for finding in req.audit_findings])
    letter = f"""Date: July 29, 2026

To,
Billing & Customer Operations Department
{req.utility_provider}

Subject: Formal Dispute of Electricity Charges - Account #{req.account_number}

Dear Billing Manager,

I am writing to formally dispute the billing charges on my account #{req.account_number} for the service address {req.service_address} relating to the billing cycle of {req.billing_period}. 

After running a detailed audit of the billed line items against the published tariff sheet of {req.utility_provider}, we discovered significant discrepancies totaling {req.currency}{req.disputed_amount:.2f}. 

Below is the summary of audit findings and errors identified:
{findings_list}

Based on these discrepancies, I request that your department conducts a review of this statement, issue a corrected invoice, and credit my account for any overbillings. I request a response or confirmation of adjustment within 15 business days.

Thank you for your prompt attention to this matter.

Sincerely,

{req.customer_name}
Contact: Via account records
"""
    return {"letter": letter}

@app.post("/api/chat")
async def chat_with_jarvis(req: ChatRequest):
    # Determine the API key. Try override first, then environment variable.
    api_key = req.api_key_override or os.getenv("GEMINI_API_KEY")
    
    # Context prompt configuration
    context_instruction = """
You are Jarvis, a brilliant, helpful, and highly sophisticated AI Energy Consultant and Electricity Bill Auditor.
You speak in a professional, polite, yet technically sharp tone (reminiscent of Tony Stark's assistant Jarvis: articulate, refined, and intelligent).
You help users audit their electricity bills, understand complex billing parameters (like contracted load, peak demand, power factor, reactive energy, surcharges, meter multiplier, and tariff sheets), and optimize energy consumption.

Guidelines:
- Give very actionable tips (e.g. installing capacitor banks for low power factor, shifting usage to off-peak, checking meter multipliers, sizing solar/inverter setups).
- Keep formatting clean, using bold headers and markdown tables where appropriate.
- Refer to yourself as "Jarvis".
- If the user has uploaded/shared a bill, use that context to answer specific questions.
"""
    
    if req.bill_context:
        context_instruction += f"\nActive Bill Context: {json.dumps(req.bill_context, indent=2)}\n"

    # If no API key is available, use a fallback offline model response to prevent crash.
    if not api_key or api_key == "your_gemini_api_key_here":
        # Offline smart chatbot mockup
        message_lower = req.message.lower()
        
        reply = "Sir, I am currently running in Offline mode as the Google AI Studio API Key is not set or requires configuration in the **Settings** panel. However, I can analyze your query locally.\n\n"
        
        if "power factor" in message_lower or "pf" in message_lower:
            reply += "Regarding **Power Factor (PF)**:\n- It measures how effectively electrical power is converted into useful work output. A low PF (under 0.90) means inductive loads are drawing lagging current, leading to reactive power consumption.\n- **Recommendation**: Installing **capacitor banks** near major motors/inductive loads will neutralize lagging current, improve PF to ~0.98, and wipe out utility low-PF penalties. In your sample, correcting your PF of 0.84 could save you up to 10% in billing penalties."
        elif "demand" in message_lower or "peak load" in message_lower:
            reply += "Regarding **Peak Demand & Contracted Demand**:\n- Utilities bill commercial/industrial clients based on the maximum power (kW or kVA) drawn during any 15-minute interval.\n- If your peak demand exceeds your contracted load, you'll incur heavy demand charges or over-demand penalties.\n- **Recommendation**: Implement a demand controller system, shift high-power machinery schedules, or apply to increase your contracted load if your peak demand consistently breaches it."
        elif "dispute" in message_lower or "letter" in message_lower or "complain" in message_lower:
            reply += "Sir, if you wish to file a dispute:\n1. Navigate to the **Dispute Reports** tab.\n2. We will generate a formal letter outlining the discrepancies (such as tax miscalculations or meter multiplier errors).\n3. Send it directly to your utility company's billing division."
        elif "hello" in message_lower or "hi" in message_lower or "help" in message_lower:
            reply += "Greetings, Sir. I am Jarvis, your utility audit consultant. I can explain charges on your bill, show you how power factor penalties are calculated, or guide you in drafting a billing dispute. How can I assist you today?"
        else:
            reply += "To assist you with electricity terms, please check your settings. I can answer questions on energy consumption, solar ROI, or explain utility pricing components. What would you like to explore?"
            
        return {"response": reply, "offline": True}

    try:
        # Initialize Gemini API
        genai.configure(api_key=api_key)
        
        # We will use the latest recommended model for chats, e.g. gemini-1.5-flash
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=context_instruction
        )
        
        # Format history for Google Generative AI chat API
        # The history format for gemini: list of dictionaries with 'role' ('user' or 'model') and 'parts'
        formatted_history = []
        for msg in req.history:
            formatted_history.append({
                "role": "user" if msg.role == "user" else "model",
                "parts": [msg.parts]
            })
            
        chat = model.start_chat(history=formatted_history)
        response = chat.send_message(req.message)
        
        return {"response": response.text, "offline": False}
        
    except Exception as e:
        # Graceful error handle with a fallback prompt report
        return {
            "response": f"Sir, I encountered an error communicating with Google AI Studio: {str(e)}.\n\nRunning in local fallback: Please double-check your API key in the Settings tab.",
            "offline": True
        }
