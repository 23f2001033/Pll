"""Synthetic Indian PII + secret generator -> labeled JSONL for NER training/eval.

Output line schema: {"text": str, "spans": [{"start": int, "end": int, "label": str, "value": str}]}
NER training labels (the fine-tune targets): PERSON, ADDRESS, ORG.
Structured types (EMAIL, PHONE, AADHAAR, PAN, IFSC, CARD, UPI, AWS_KEY, JWT, PRIVATE_KEY,
SECRET) are also emitted in spans -> used for the eval/regex tests and the OOD set.
"""
import base64, json, os, random, string

rng = random.Random(42)  # reproducible

# ---- Verhoeff (Aadhaar) ----------------------------------------------------
_D = [
    [0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],
    [3,4,0,1,2,8,9,5,6,7],[4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],
    [6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],[8,7,6,5,9,3,2,1,0,4],
    [9,8,7,6,5,4,3,2,1,0]]
_P = [
    [0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],
    [8,9,1,6,0,4,3,5,2,7],[9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],
    [2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8]]
_INV = [0,4,3,2,1,5,6,7,8,9]

def verhoeff_check_digit(number: str) -> str:
    c = 0
    for i, item in enumerate(reversed(number)):
        c = _D[c][_P[(i + 1) % 8][int(item)]]
    return str(_INV[c])

def verhoeff_validate(number: str) -> bool:
    c = 0
    for i, item in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(item)]]
    return c == 0

def gen_aadhaar() -> str:
    body = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))  # 11 digits, no 0/1 lead
    full = body + verhoeff_check_digit(body)
    assert verhoeff_validate(full)
    # often printed grouped: 1234 5678 9012
    return f"{full[:4]} {full[4:8]} {full[8:]}" if rng.random() < 0.5 else full

# ---- Luhn (cards) ----------------------------------------------------------
def luhn_check_digit(payload: str) -> str:
    s = 0
    for i, ch in enumerate(reversed(payload)):  # payload rightmost is doubled (check digit will sit at pos 0)
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9: d -= 9
        s += d
    return str((10 - (s % 10)) % 10)

def luhn_validate(card: str) -> bool:
    s = 0
    for i, ch in enumerate(reversed(card)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9: d -= 9
        s += d
    return s % 10 == 0

def gen_card() -> str:
    payload = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))  # Visa-like 15 + check
    full = payload + luhn_check_digit(payload)
    assert luhn_validate(full)
    return " ".join(full[i:i+4] for i in range(0, 16, 4)) if rng.random() < 0.5 else full

# ---- Other Indian PII ------------------------------------------------------
_PAN_TYPE = "PCHABGJLFT"  # 4th char = holder type
def gen_pan() -> str:
    L = string.ascii_uppercase
    return ("".join(rng.choice(L) for _ in range(3)) + rng.choice(_PAN_TYPE) + rng.choice(L)
            + "".join(str(rng.randint(0, 9)) for _ in range(4)) + rng.choice(L))

_BANKS = ["HDFC","ICIC","SBIN","UTIB","PUNB","KKBK","YESB","IDIB"]
def gen_ifsc() -> str:
    return rng.choice(_BANKS) + "0" + "".join(rng.choice(string.ascii_uppercase+string.digits) for _ in range(6))

def gen_phone() -> str:
    return str(rng.randint(6, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(9))

_FIRST = ["Ramesh","Anjali","Vikas","Priya","Sunil","Meena","Arjun","Kavya","Rohit","Neha","Imran","Fatima"]
_LAST  = ["Kumar","Sharma","Patel","Reddy","Iyer","Gupta","Khan","Singh","Nair","Das","Mehta","Bose"]
def gen_person() -> str: return f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"

def gen_email(p=None):
    n = (p or gen_person()).lower().replace(" ", ".")
    return f"{n}{rng.randint(1,99)}@{rng.choice(['gmail.com','outlook.com','yahoo.in'])}"

def gen_upi(p=None):
    n = (p or gen_person()).lower().split()[0]
    return f"{n}{rng.randint(1,999)}@{rng.choice(['okhdfcbank','oksbi','okicici','ybl','paytm'])}"

_CITY = ["Kanpur","Pune","Jaipur","Kochi","Indore","Surat","Nagpur","Patna"]
_STATE = ["Uttar Pradesh","Maharashtra","Rajasthan","Kerala","Madhya Pradesh","Gujarat","Bihar"]
def gen_address() -> str:
    pin = str(rng.randint(1, 8)) + "".join(str(rng.randint(0, 9)) for _ in range(5))
    return f"{rng.randint(1,299)}, {rng.choice(['MG Road','Civil Lines','Sector '+str(rng.randint(1,40)),'Gandhi Nagar'])}, {rng.choice(_CITY)}, {rng.choice(_STATE)} - {pin}"

_ORG = ["Acme Traders Pvt Ltd","Delta Exports","Nexus Solutions","Globe Imports","Zenith Pvt Ltd","Megha Suppliers"]
def gen_org() -> str: return rng.choice(_ORG)

# ---- Secrets ---------------------------------------------------------------
def _rand(n, alphabet=string.ascii_letters+string.digits): return "".join(rng.choice(alphabet) for _ in range(n))
def gen_aws_key() -> str: return "AKIA" + _rand(16, string.ascii_uppercase+string.digits)
def gen_aws_secret() -> str: return _rand(40, string.ascii_letters+string.digits+"/+")
def gen_github_token() -> str: return "ghp_" + _rand(36)
def gen_high_entropy() -> str: return base64.b64encode(os.urandom(30)).decode().rstrip("=")
def gen_jwt() -> str:
    b64 = lambda o: base64.urlsafe_b64encode(json.dumps(o).encode()).decode().rstrip("=")
    return f"{b64({'alg':'HS256','typ':'JWT'})}.{b64({'sub':_rand(8),'name':gen_person()})}.{_rand(43)}"
def gen_private_key() -> str:
    body = base64.b64encode(os.urandom(64)).decode()
    return "-----BEGIN RSA PRIVATE KEY-----\n" + body + "\n-----END RSA PRIVATE KEY-----"

# ---- Templates -> labeled examples -----------------------------------------
# Each template lists (text_with_{slots}, [slot->LABEL]). Slots are filled and char spans recorded.
_GENERATORS = {
    "PERSON": gen_person, "ADDRESS": gen_address, "ORG": gen_org, "EMAIL": gen_email,
    "PHONE": gen_phone, "AADHAAR": gen_aadhaar, "PAN": gen_pan, "IFSC": gen_ifsc,
    "CARD": gen_card, "UPI": gen_upi, "AWS_KEY": gen_aws_key, "JWT": gen_jwt,
    "PRIVATE_KEY": gen_private_key, "SECRET": gen_high_entropy,
}
_TEMPLATES = [
    "Hi, this is {PERSON} from {ORG}. Reach me on {PHONE} or {EMAIL}.",
    "Customer {PERSON} (Aadhaar {AADHAAR}, PAN {PAN}) lives at {ADDRESS}.",
    "Please refund to UPI {UPI}; account routed via IFSC {IFSC}.",
    "Charge card {CARD} for the order placed by {PERSON} at {ORG}.",
    "Deploy script uses AWS key {AWS_KEY} and token {JWT} - rotate before sharing.",
    "Config leaked: {PRIVATE_KEY} and api_secret={SECRET}.",
    "Ship to {PERSON}, {ADDRESS}. Invoice from {ORG}, contact {EMAIL}.",
]

def make_example(template: str):
    spans, text, cursor = [], "", 0
    parts, i = [], 0
    # naive slot fill that records spans
    import re
    out = ""
    for m in re.finditer(r"\{(\w+)\}", template):
        out += template[i:m.start()]
        label = m.group(1)
        val = _GENERATORS[label]()
        start = len(out); out += val; end = len(out)
        spans.append({"start": start, "end": end, "label": label, "value": val})
        i = m.end()
    out += template[i:]
    return {"text": out, "spans": spans}

def main(n=8000, path="data/synth.jsonl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(n):
            f.write(json.dumps(make_example(rng.choice(_TEMPLATES)), ensure_ascii=False) + "\n")
    print(f"wrote {n} examples -> {path}")

if __name__ == "__main__":
    main()
