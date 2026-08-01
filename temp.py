import requests
import os

acts = {
   
    "Offer_Letter": "https://setupfilings.com/wp-content/uploads/Sample-Template-for-designing-a-Simple-Best-Offer-Letter_-setupfilings.pdf",
    "Appointment_Letter": "https://7752519.fs1.hubspotusercontent-na1.net/hubfs/7752519/e-Books/Appointment%20Letter%20Format.pdf",
    "Employment_Agreement": "https://akriviahcm.com/resources/wp-content/uploads/2022/01/CONTRACTUAL-EMPLOYMENT-AGREEMENT-TEMPLATE.pdf",
    "NDA": "https://www.nsilindia.co.in/sites/default/files/NDA%20-%20RFQ%20for%20ISRO%27s%20Heavy%20Lift%20Launcher%2C%20LVM3%20Production%20under%20a%20PPP%20with%20NSIL.pdf",
    "Non_Compete": "https://isip.piconepress.com/courses/temple/engr_4296/lectures/2012_spring/lecture_14a.pdf",
    "House_Rent_Agreement": "https://img.indiafilings.com/guides/sample-format/residential-rental-agreement-format.pdf",
    "Leave_And_License_Agreement": "https://mediacdn.99acres.com/7808/18/156178221O-1547511608-Proforma_of_the_allotment_letter_and_agreement_for_sale.pdf",
    "Commercial_Lease": "https://sbi.bank.in/webapp/webfiles/uploads/files/1525784382619_AGREEMENT.pdf",
    "Loan_Agreement": "https://www.sammaancapital.com/media/uploads/downloads/model-loan-agreement.pdf",
    "Home_Loan": "https://www.jana.bank.in/images/PDF/Home-Loan-Agreement.pdf",
    "Personal_Loan": "https://www.ohiocountylibrary.org/document_center_uploads/wg_personal-loan-agreement-template.pdf",
    "Credit_Card_Agreement": "https://callfederal.org/files/Credit-Card-Agreement.pdf",
    "Partnership_Agreement": "https://vakilsearch.com/documents/partnership-deed-format-download",
    "Service_Agreement": "https://mylearninghub.com/files/mlh-saas-agreement.pdf",
    "Vendor_Agreement": "https://www.pandadoc.com/vendor-agreement-template/",
    "Consultancy_Agreement": "https://www.startupindia.gov.in/content/dam/invest-india/Templates/public/Tools_templates/internal_templates/Lets_Venture/CONSULTANCY_AGREEMENT.pdf",
    "SaaS_Agreement": "https://www.acc.com/sites/default/files/program-materials/upload/Cooley%20SaaS%20Agreement%20ACC%20Form.pdf",
    "Privacy_Policy": "https://www.termsfeed.com/public/uploads/2021/12/sample-privacy-policy-template.pdf",
    "Terms_of_Service": "https://www.iubenda.com/wp-content/uploads/2024/09/Sample-Terms-of-Service-Template_PDF-3.pdf",
    "Cookie_Policy": "https://www.iubenda.com/wp-content/uploads/2024/09/Sample-Cookie-Policy-Template_PDF-3.pdf",
    "Refund_Policy": "https://www.termsfeed.com/public/uploads/2021/12/sample-return-refund-policy-template.pdf",
    "Warranty_Terms": "https://www.scribd.com/document/96882392/Warranty-Agreement",
    "Return_Policy": "https://eworldfulfillment.com/wp-content/uploads/2021/01/Return-Policy-Sample-Template.pdf"

}

os.makedirs("Smart_Contracts", exist_ok=True)

for name, url in acts.items():
    print(f"Downloading {name}...")
    r = requests.get(url)
    with open(f"Smart_Contracts/{name}.pdf", "wb") as f:
        f.write(r.content)

print("Done!")

# import os

# files = [
#     "Offer_Letter",
#     "Appointment_Letter",
#     "Employment_Agreement",
#     "NDA",
#     "Non_Compete",
#     "House_Rent_Agreement",
#     "Leave_And_License_Agreement",
#     "Commercial_Lease",
#     "Loan_Agreement",
#     "Home_Loan",
#     "Personal_Loan",
#     "Credit_Card_Agreement",
#     "Partnership_Agreement",
#     "Service_Agreement",
#     "Vendor_Agreement",
#     "Consultancy_Agreement",
#     "SaaS_Agreement",
#     "Privacy_Policy",
#     "Terms_of_Service",
#     "Cookie_Policy",
#     "Refund_Policy",
#     "Warranty_Terms",
#     "Return_Policy"
# ]

# folder = "Acts"

# for file in files:
#     path = os.path.join(folder, f"{file}.pdf")
#     if os.path.exists(path):
#         os.remove(path)
#         print(f"Deleted: {path}")
#     else:
#         print(f"Not found: {path}")

# print("Done!")