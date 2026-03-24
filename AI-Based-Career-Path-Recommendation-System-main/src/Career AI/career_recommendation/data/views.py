from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib import messages
from django.http import JsonResponse, HttpResponseBadRequest
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST
from django.conf import settings
from django.utils.crypto import get_random_string
import traceback
import os
import json
import logging
import numpy as np
import pandas as pd
import joblib
import pickle
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# Define BASE_DIR for model and encoder loading
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ------------------ Pages ------------------

def home(request):
    return render(request, 'data/home.html')

def signup(request):
    if request.method == 'POST':
        first_name = request.POST.get('first_name')
        last_name = request.POST.get('last_name')
        email = request.POST.get('email')
        password1 = request.POST.get('password1')
        password2 = request.POST.get('password2')

        if password1 != password2:
            messages.error(request, "Passwords do not match.")
            return redirect('signup')

        if User.objects.filter(username=email).exists():
            messages.error(request, "Email already registered.")
            return redirect('signup')

        user = User.objects.create_user(username=email, email=email, password=password1,
                                        first_name=first_name, last_name=last_name)
        user.save()
        messages.success(request, "Account created successfully! Please log in.")
        return redirect('login')

    return render(request, 'data/signup.html')

def login_view(request):
    if request.method == 'POST':
        email = request.POST.get('email')
        password = request.POST.get('password')
        user = authenticate(request, username=email, password=password)
        if user:
            login(request, user)
            return redirect('landing')
        else:
            messages.error(request, "Invalid email or password.")
            return redirect('login')
    return render(request, 'data/login.html')

@login_required
def landing(request):
    return render(request, 'data/landing.html', {'user': request.user})

def after_landing(request):
    return render(request, "data/after_landing.html")

def about(request):
    return render(request, 'about.html')

def tenth(request):
    return render(request, "data/10th.html")

def twelfth(request):
    return render(request, "data/12th.html")

def degree(request):
    return render(request, "data/degree.html")

def logout_view(request):
    logout(request)
    return redirect('home')

def career_form(request):
    return render(request, "data/career.html")

def page_10th(request):
    return render(request, "data/10th.html")

def page_12th(request):
    return render(request, "data/12th.html")


# ------------------ Prediction ------------------

#10th
@csrf_exempt
def predict(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method."})

    try:
        data = json.loads(request.body)
        category = data.get("category", "")
        
        if category != "10th":
            return JsonResponse({"error": "Only 10th category is currently supported."})
        
        board = data.get("board")
        if not board:
            return JsonResponse({"error": "Please select your board."})

        # ---------------- State Board ----------------
        if board == "State":
            model_path = os.path.join(BASE_DIR, "data/datasets/10th/State/rf_10th_recomm_model.pkl")
            fav_encoder_path = os.path.join(BASE_DIR, "data/datasets/10th/State/le_fav_encoder.pkl")
            rec_encoder_path = os.path.join(BASE_DIR, "data/datasets/10th/State/le_rec_encoder.pkl")
            
            # The exact column names used during training
            feature_columns = ["Kannada", "English", "Hindi", "Science", "SocialScience", "Maths", "FavoriteSubject"]

            if not os.path.exists(model_path):
                return JsonResponse({"error": f"Model not found at {model_path}"})
            
            model = joblib.load(model_path)
            le_fav = joblib.load(fav_encoder_path)
            le_rec = joblib.load(rec_encoder_path)

            # Process marks (first 6 features)
            marks_features = []
            for sub in feature_columns[:-1]:
                val = data.get(sub, 33)
                try:
                    val = int(val)
                    val = max(33, min(100, val)) # Clamp between 33 and 100
                except (ValueError, TypeError):
                    val = 33
                marks_features.append(val)

            # Process FavoriteSubject
            fav_subject = data.get("FavoriteSubject", "")
            # Ensure we don't pass a raw list to transform if it's expecting a specific shape
            if fav_subject not in le_fav.classes_:
                fav_encoded = 0 
            else:
                # transform expects an array-like; [0] extracts the scalar from the resulting numpy array
                fav_encoded = int(le_fav.transform(np.array([fav_subject]))[0])
            
            marks_features.append(fav_encoded)

            # Build DataFrame (Correct way to pass to Scikit-Learn models)
            features_df = pd.DataFrame([marks_features], columns=feature_columns)

            # Predict
            # Some models return a list, others a numpy array. [0] gets the first prediction.
            prediction_numeric = model.predict(features_df)[0]

            # Convert back to string
            # inverse_transform needs an array-like input
            recommendation_str = le_rec.inverse_transform(np.array([prediction_numeric]))[0]

            return JsonResponse({"recommendation": str(recommendation_str)})

        # ---------------- CBSE/ICSE Board ----------------
        elif board in ["CBSE", "ICSE"]:
            model_path = os.path.join(BASE_DIR, "data", "datasets", "10th", "Cbse-icse", f"10th_{board.lower()}_recc.pkl")
            
            if not os.path.exists(model_path):
                return JsonResponse({"error": "Board model not found."})
                
            model = joblib.load(model_path)
            subjects = ["English", "SecondLanguage", "Maths", "Science", "SocialScience"]

            marks_data = []
            for sub in subjects:
                try:
                    val = int(data.get(sub, 33))
                except:
                    val = 33
                marks_data.append(val)

            # Note: Creating a new LabelEncoder here might be risky if it doesn't match training.
            # Ideally, load the saved LabelEncoder used during training.
            fav = data.get("FavoriteSubject", "")
            subject_index_map = {
                "English": 0,
                "SecondLanguage": 1,
                "Maths": 2,
                "Science": 3,
                "SocialScience": 4
            }

            interested_enc = subject_index_map.get(fav, 0)
            marks_data.append(interested_enc)


            features_df = pd.DataFrame([marks_data], columns=subjects + ["InterestedSubject_enc"])

            prediction = model.predict(features_df)[0]
            return JsonResponse({"recommendation": str(prediction)})

        else:
            return JsonResponse({"error": "Invalid board selected."})

    except Exception as e:
        # Log the full error to your console for debugging
        print(f"Prediction Error: {str(e)}")
        return JsonResponse({"error": str(e)})




#PCMB
PCMB_BASE = os.path.join(BASE_DIR, "data/datasets/12th/PCMB")

try:
    PCMB_MODEL_REC = pickle.load(open(os.path.join(PCMB_BASE, "rec_model.pkl"), "rb"))
    PCMB_MODEL_EXAM = pickle.load(open(os.path.join(PCMB_BASE, "exam_model.pkl"), "rb"))
    print("PCMB models loading Sucessfull...")

except Exception as e:
    print("PCMB load error:", e)
    PCMB_MODEL_REC = None
    PCMB_MODEL_EXAM = None

PCMB_DEGREE_MAP = {
    # Medical Degree (ci == 1)
    100: "MBBS (Bachelor of Medicine and Bachelor of Surgery)",
    101: "BDS (Bachelor of Dental Surgery)",
    102: "BAMS (Bachelor of Ayurvedic Medicine and Surgery)",
    103: "BHMS (Bachelor of Homeopathic Medicine and Surgery)",
    104: "BNYS (Bachelor of Naturopathy and Yogic Sciences)",
    105: "BUMS (Bachelor of Unani Medicine and Surgery)",
    106: "Not eligible",

    # Nursing & Health Management (ci == 2)
    200: "B.Sc Nursing",
    201: "B.Sc Public Health & Community Health",
    202: "B.Sc Allied Health Sciences",
    203: "B.Sc Health Administration",
    204: "B.Sc Hospital Management",

    # Diagnostic & Lab Sciences (ci == 3)
    300: "B.Sc Medical Laboratory Technology (MLT)",
    301: "B.Sc Radiology and Imaging Technology",
    302: "B.Sc Medical Imaging Technology",
    303: "B.Sc Medical Record Science",
    304: "Allied Medical Support / Technician Courses",

    # Vision & Operation Support (ci == 4)
    400: "B.Sc Optometry",
    401: "B.Sc Optometry & Vision Science / Vision Technology",
    402: "B.Sc Anesthesia & Operation Theatre Technology",
    403: "Operation Theatre / Vision Technician Diploma",

    # Clinical & Specialized Tech (ci == 5)
    500: "B.Sc Cardiac Care Technology / Perfusion Technology",
    501: "B.Sc Dialysis Technology / Critical Care Technology",
    502: "B.Sc Emergency & Trauma Care Technology",
    503: "B.Sc Allied Clinical Technician Courses",

    # Physical & Occupational Therapy Sciences (ci == 6)
    600: "BASLP / B.Sc Speech & Hearing",
    601: "B.Sc Speech Therapy / Communication Disorders",
    602: "B.Sc Hearing and Language Rehabilitation",
    603: "Diploma in Audiology / Assistant Audiology Courses",

    # Speech & Audiology (ci == 7)
    700: "B.Sc Audiology and Speech Language Pathology",
    701: "B.Sc Speech Therapy / Communication Disorders",
    702: "B.Sc Hearing and Language Rehabilitation",
    703: "Diploma / Assistant Audiology Courses",


    # Pharmacy (ci == 8)
    800: "B.Pharm (Bachelor of Pharmacy)",
    801: "Pharm.D (Doctor of Pharmacy)",
    802: "D.Pharm (Diploma in Pharmacy)",
    803: "Allied Chemistry Courses",

    # Chemical Technology Courses (ci == 9)
    900: "B.Sc Pharmaceutical Chemistry",
    901: "B.Sc Analytical Chemistry",
    902: "B.Sc Applied Chemistry",
    903: "B.Sc Industrial Chemistry",
    904: "B.Sc Chemistry (General)",

    # Core & Applied Biotechnology (ci == 10)
    1000: "B.Sc Biotechnology",
    1001: "B.Sc Microbiology / B.Sc Biochemistry",
    1002: "B.Sc Genetics / B.Sc Life Sciences",
    1003: "B.Sc Molecular Biology / Cellular Biology",
    1004: "B.Sc Basic Biology / Applied Life Science",

    # Advanced & Computational Biology (ci == 11)
    1100: "B.Tech Biotechnology / B.Tech Genetic Engineering",
    1101: "B.Tech Bioinformatics / B.Sc Bioinformatics",
    1102: "B.Sc Biophysics",
    1103: "B.Sc Computational Biology / B.Sc Systems Biology",

    # Tech & Research-Based Biology (ci == 12)
    1200: "B.Tech Biomedical Engineering / B.Tech Bioprocess Technology",
    1201: "B.Sc Immunology / B.Sc Pathology",
    1202: "B.Sc Biochemical Engineering / B.Sc Applied Bioengineering",
    1203: "B.Sc General Biotech Support Courses",

    # BOTANY (Expanded) (ci == 13)
    1300: "B.Sc Botany",
    1301: "B.Sc Plant Science",
    1302: "B.Sc Applied Plant Biology",
    1303: "B.Sc General Plant Biology / B.Sc Life Science",

    # Applied Plant Biology (ci == 14)
    1400: "B.Sc Plant Biotechnology",
    1401: "B.Sc Plant Genetics & Molecular Biology",
    1402: "B.Sc Plant Physiology / B.Sc Plant Pathology",
    1403: "B.Sc Botany (Applied Focus)",

    # Agriculture-Oriented Botany (ci == 15)
    1500: "B.Sc Agriculture Botany",
    1501: "B.Sc Plant Protection / B.Sc Crop Physiology",
    1502: "B.Sc Seed Technology / B.Sc Agricultural Botany",
    1503: "B.Sc Applied Agriculture with Botany",

    # Core Zoology (ci == 16)
    1600: "B.Sc Zoology",
    1601: "B.Sc Animal Biology",
    1602: "B.Sc Animal Science",
    1603: "B.Sc General Zoology / Life Sciences",

    # Specialized Animal Studies (ci == 17)
    1700: "B.Sc Wildlife Biology / B.Sc Entomology",
    1701: "B.Sc Animal Physiology / Comparative Anatomy",
    1702: "B.Sc Ecology & Animal Behaviour",
    1703: "B.Sc Field Biology / Applied Zoology",

    # Applied & Veterinary-Linked Zoology (ci == 18)
    1800: "B.Sc Veterinary Zoology / Animal Genetics & Evolution",
    1801: "B.Sc Animal Biotechnology / Animal Breeding Science",
    1802: "B.Sc Aquaculture / B.Sc Fishery Biology",
    1803: "B.Sc Zoology (Applied Animal Care Focus)",

    # Animal Studies (Applied Biology) (ci == 19)
    1900: "B.Sc Animal Husbandry",
    1901: "B.Sc Dairy Science / Livestock Management",
    1902: "B.Sc Poultry Science / Fishery Biology / Aquaculture",
    1903: "B.Sc General Animal Science / Farm Animal Care",

    # Advanced Veterinary Fields (ci == 20)
    2000: "B.Sc Veterinary Microbiology / Veterinary Public Health",
    2001: "B.Sc Animal Nutrition & Breeding / Animal Biotechnology",
    2002: "B.Sc Livestock Production & Management",

    # Core Veterinary Degrees (ci == 21)
    2100: "B.V.Sc & A.H (Veterinary Science & Animal Husbandry)",
    2101: "B.Sc Veterinary Science",
    2102: "B.Sc General Animal Care / Pre-Veterinary Studies",
    2103: "Diploma in Veterinary Assistant / Animal Health Worker",

    # Core Agriculture Degrees (ci == 22)
    2200: "B.Sc Agriculture",
    2201: "B.Sc Agronomy / B.Sc Soil Science & Water Management",
    2202: "B.Sc Seed Technology / B.Sc Crop Physiology / B.Sc Plant Protection",
    2203: "B.Sc General Agriculture Studies / Plant Production",

    # Agri-Tech & Engineering (ci == 23)
    2300: "B.Tech Agricultural Engineering",
    2301: "B.Sc Agricultural Biotechnology / B.Sc Precision Agriculture",
    2302: "B.Sc Crop Production Technology / B.Sc Smart Farming & Agri-Automation",
    2303: "B.Sc General Agri-Tech Programs",

    # Agricultural Business & Rural Development (ci == 24)
    2400: "B.Sc Agricultural Economics / BBA Agribusiness Management",
    2401: "B.Sc Agricultural Marketing / B.Sc Rural Development",
    2402: "B.Sc Farm Management / Rural Administration",
    2403: "B.Voc Agribusiness / Diploma in Farm Operations",

    # Core Forestry (ci == 25)
    2500: "B.Sc Forestry",
    2501: "B.Sc Forest Ecology",
    2502: "B.Sc Forestry (General)",
    2503: "B.Sc Forest Studies (Basic)",

    # Applied & Conservation Forestry (ci == 26)
    2600: "B.Sc Silviculture & Agroforestry",
    2601: "B.Sc Wildlife & Forest Conservation",
    2602: "B.Sc Forest Resource Management",
    2603: "B.Sc Forest Ecology & Environment",

    # Technical Forestry (ci == 27)
    2700: "B.Sc Wood Science & Technology",
    2701: "B.Sc Environmental Forestry",
    2702: "B.Sc Forest Engineering (Applied)",

    # Core Environmental Studies (ci == 28)
    2800: "B.Sc Environmental Science",
    2801: "B.Sc Environmental Management / B.Sc Ecology & Environment",
    2802: "B.Sc Environmental Studies (General)",

    # Earth & Geosciences (ci == 29)
    2900: "B.Sc Earth Science / B.Sc Geology",
    2901: "B.Sc Climate Science & Sustainability / B.Sc Earth & Atmospheric Sciences",
    2902: "B.Sc Geoscience / Earth Studies",

    # Environmental Engineering & Tech (ci == 30)
    3000: "B.Tech Environmental Engineering",
    3001: "B.Tech Renewable Energy Engineering",
    3002: "B.Tech Climate Technology / Energy Materials",

    # Applied & Research-Focused Environmental Degrees (ci == 31)
    3100: "B.Sc Sustainable Development",
    3101: "B.Sc Ecology & Biodiversity",
    3102: "B.Sc Marine Biology / Coastal Ecosystems",

    # Marine Science and AquaCulture (ci == 32)
    3200: "B.Sc Marine Biology / B.Sc Oceanography (Biological)",
    3201: "B.Sc Fisheries Science / B.Sc Aquaculture Technology",
    3202: "B.Sc Coastal Aquaculture / B.Sc Marine Resource Management",
    3203: "Diploma in Fisheries / Marine Studies",

    # Geology & Planetary Science (ci == 33)
    3300: "B.Sc Geology (Advanced Track)",
    3301: "B.Sc Atmospheric Science / B.Sc Climate Modeling",
    3302: "B.Sc Planetary Science / B.Sc Remote Sensing & GIS",
    3303: "Diploma in Geological Studies / Surveying",

    # Ocean and Earth system and Space Earth combined (ci == 34)
    3400: "B.Sc Earth System Science / B.Sc Ocean & Climate Science",
    3401: "B.Sc Geoinformatics / B.Sc Environmental Data Science",
    3402: "B.Sc Earth & Environmental Studies (General)",

    # Core Nutrition (ci == 35)
    3500: "B.Sc Food Science & Nutrition",
    3501: "B.Sc Nutritional Biochemistry / B.Sc Dietetics",
    3502: "B.Sc Clinical Nutrition",
    3503: "B.Sc Applied Food Science",

    # Food Technology & Processing (ci == 36)
    3600: "B.Tech Food Processing & Preservation Technology",
    3601: "B.Sc Food Technology",
    3602: "B.Sc Food Chemistry / Food Microbiology",
    3603: "Diploma in Food Processing",

    # Food Quality & Health Applied Studies (ci == 37)
    3700: "B.Sc Food Quality Assurance",
    3701: "B.Sc Nutraceuticals / B.Sc Functional Foods",
    3702: "B.Sc Food & Health Management",

    # Core & Applied Psychology (ci == 38)
    3800: "B.Sc Psychology / B.Sc Counselling Psychology / B.Sc Applied Psychology",
    3801: "B.A Psychology / B.A Applied Psychology",
    3802: "B.Sc Clinical Psychology / B.Sc Mental Health",
    3803: "B.A Psychology (General) / Diploma in Psychology",

    # Advanced Cognitive Sciences (ci == 39)
    3900: "B.Sc Behavioural Science / Cognitive Neuroscience / Brain & Cognitive Science",
    3901: "B.Sc Cognitive Science / Cognitive Psychology",
    3902: "B.Sc Neuroscience / Neuropsychology",
    3903: "B.Sc Neuro Cognitive Studies / Diploma in Cognitive Science",

    # Human Development & Research (ci == 40)
    4000: "B.Sc Human Development / Human Ecology",
    4001: "B.Sc Neurobiology / Human Physiology",
    4002: "B.Sc Behavioural & Developmental Studies / Child Development",
    4003: "Diploma in Human Development / Child Psychology",

    # Behavioural & Crime Studies (ci == 41)
    4100: "B.Sc Criminology / Criminal Justice",
    4101: "B.Sc Criminal Psychology / Behavioural Criminology",
    4102: "B.A Crime & Society / Diploma in Criminology",

    # Software & Computing Engineering (ci == 42)
    4200: "B.E/B.Tech Computer Science & Engineering (CSE)",
    4201: "B.E/B.Tech Information Science & Engineering / B.Tech Software Engineering",
    4202: "B.E/B.Tech Information Technology / B.Tech Computer Systems Engineering",
    4203: "B.Sc Computer Science / BCA (Advanced Track)",
    4204: "BCA General / Diploma in Computer Engineering",

    # AI & ML & Data Tech (ci == 43)
    4300: "B.Tech AI & Data Science / Machine Learning",
    4301: "B.Tech Information Science",
    4302: "B.Tech Data Science / B.Sc Data Science (Advanced)",
    4303: "B.Sc Artificial Intelligence / BCA AI & Data Analytics",
    4304: "Diploma in AI Tools / Data Operations",

    # Electronics & Computing Systems (ci == 44)
    4400: "B.E/B.Tech Electronics & Communication Engineering (ECE)",
    4401: "B.Tech Telecommunication Engineering",
    4402: "B.Tech Mechatronics / Robotics Engineering",
    4403: "B.Sc Electronics / B.Sc Mechatronics",
    4404: "Diploma in Electronics / Mechatronics",

    # Computer Applications & Sciences (ci == 45)
    4500: "BCA",
    4501: "B.Sc Computer Science",
    4502: "B.Sc Information Technology",
    4503: "Diploma in Computer Applications",

    # Data & Analytics Sciences (ci == 46)
    4600: "B.Tech AI & Data Analytics",
    4601: "B.Tech Data Science & Engineering",
    4602: "B.Sc Business Analytics",
    4603: "B.Sc Statistics / Applied Statistics",
    4604: "BBA Business Analytics / Diploma in Data Operations",

    # Hardware–Software Hybrid (ci == 47)
    4700: "B.Tech Electronics & Computer Engineering",
    4701: "B.Tech Mechatronics Engineering",
    4702: "B.Tech Robotics / Automation / IoT Engineering",
    4703: "B.Tech Embedded Systems",
    4704: "Diploma in Robotics / Automation",

    # Core Engineering (ci == 48)
    4800: "B.Tech Mechanical Engineering",
    4801: "B.Tech Civil Engineering / B.Tech Industrial Engineering",
    4802: "B.Tech Automobile Engineering / Manufacturing Engineering",
    4803: "B.Sc Mechanical Systems / Diploma in Mechanical",
    4804: "Diploma in Civil / Mechanical / Production",

    # Electrical and Electronics & Instrumentation (ci == 49)
    4900: "B.Tech Electrical & Electronics Engineering (EEE)",
    4901: "B.Tech Electronics & Communication Engineering (ECE)",
    4902: "B.Tech Instrumentation Engineering / Control Systems",
    4903: "Diploma in Electrical / Electronics",
    4904: "Diploma in Instrumentation Technology",

    # Engineering & Aerospace (ci == 50)
    5000: "B.Tech Aeronautical Engineering",
    5001: "B.Tech Aerospace Engineering",
    5002: "B.Tech Avionics",
    5003: "Diploma in Aviation Engineering Technology",

    # Aviation Science (ci == 51)
    5100: "B.Sc Aviation",
    5101: "B.Sc Air Traffic Management",
    5102: "Diploma in Airport & Cabin Crew Management",

    # Pilot & Aviation Operation (ci == 52)
    5200: "Commercial Pilot License (CPL)",
    5201: "Aircraft Maintenance Engineering (AME)",
    5202: "Ground & Dispatcher Courses",

    # Space & Astronomy (ci == 53)
    5300: "B.Sc Space Science",
    5301: "B.Sc Astronomy / Astrophysics",
    5302: "B.Tech Aerospace Engineering",
    5303: "B.Tech Avionics / Space Technology",
    5304: "B.Sc Physics (Astronomy Specialization)",

    # Architecture & Design (ci == 54)
    5400: "B.Arch",
    5401: "B.Plan",
    5402: "B.Des Interior Architecture / Spatial Design",
    5403: "Diploma in Architectural Drafting / CAD Design",

    # Design Streams (ci == 55)
    5500: "B.Des Product Design / UI-UX / Interaction Design",
    5501: "B.Des Fashion Design / Visual Communication",
    5502: "B.Des Animation / Game Design / VFX",
    5503: "B.Sc Animation & Multimedia / Diploma Graphic Design",

    # Business & Startups (ci == 56)
    5600: "BBA (Finance / Marketing / HR)",
    5601: "BBA Entrepreneurship / International Business",
    5602: "BBA Business Analytics / Retail",
    5603: "Diploma in Business Administration",

    # Commerce & Accounts (ci == 57)
    5700: "B.Com Accounting & Finance / Banking",
    5701: "B.Com Economics / Finance Markets",
    5702: "B.Com E-Commerce / Computer Applications",
    5703: "Diploma in Accounting & Finance",

    # Professional Management (ci == 58)
    5800: "BMS (Bachelor of Management Studies)",
    5801: "BBA International Business / Logistics",
    5802: "BBA Supply Chain / Operations",
    5803: "Diploma in Management Studies",

    # Economics & Commerce (ci == 59)
    5900: "BA Economics / B.Sc Economics",
    5901: "B.Com Economics",
    5902: "B.Com General / BA Social Science",

    # Law & Legal Studies (ci == 60)
    6000: "BA LL.B",
    6001: "BBA LL.B",
    6002: "B.Com LL.B",
    6003: "Diploma in Paralegal Practice",

    # Government Civil Services & Public Administration (ci == 61)
    6100: "BA Political Science",
    6101: "BA Public Administration / Governance",
    6102: "Diploma in Political Studies",

    # Social Sciences (ci == 62)
    6200: "BA Sociology",
    6201: "BA History / Social Work",
    6202: "BA Humanities / Liberal Arts",

    # Liberal Arts & Human Studies (ci == 63)
    6300: "BA Sociology / Psychology / English Literature",
    6301: "BA Political Science / Social Work / Philosophy",
    6302: "BA History / Humanities",
    6303: "Diploma in Liberal Arts / Social Studies",

    # Defence Technology (ci == 64)
    6400: "B.Tech Defence Technology",
    6401: "B.Tech Military / Armament Engineering",
    6402: "B.Tech Aerospace Engineering",
    6403: "Diploma in Defence Mechatronics",

    # Military Studies (ci == 65)
    6500: "B.Sc Military Science",
    6501: "B.Sc Defence Studies",
    6502: "B.Sc Strategic & National Security Studies",

    # Armed Forces Training Tracks (ci == 66)
    6600: "NDA Integrated Program",
    6601: "Defence Management / Cadet Training",
    6602: "NCC Officer Track / Physical Training",

    # Hospitality & Tourism (ci == 67)
    6700: "BHM (Bachelor of Hotel Management)",
    6701: "BBA Hospitality & Tourism / B.Sc Hospitality",
    6702: "B.Sc Travel & Tourism / Tourism Studies",
    6703: "Diploma in Hotel Management / Tourism Operations",

    # media and communication (ci == 68)
    6800: "BA Journalism / BA Media Studies",
    6801: "B.Sc Visual Communication / BA Digital Media",
    6802: "BA Film & TV Production / Scriptwriting",
    6803: "Diploma in Journalism / Photography / Editing",

    # Social Studies & Humanities (ci == 69)
    6900: "BFA / BA Performing Arts",
    6901: "BA Theatre / Music / Dance",
    6902: "BA Visual Arts / Animation Arts",
    6903: "Diploma in Creative Arts / Music Production",

    # Integrated Teaching Degrees (ci == 70)
    7000: "B.Sc + B.Ed Integrated (Science Teaching)",
    7001: "B.A + B.Ed Integrated",
    7002: "B.A/B.Sc Education",
    7003: "D.El.Ed (Diploma in Elementary Education)",

    # Early Childhood Teaching (ci == 71)
    7100: "B.Sc / B.A Early Childhood Education",
    7101: "ECCE (Diploma in Early Childhood Care & Education)",

    # teaching / Research (ci == 72)
    7200: "B.Sc Biology / B.Sc Life Sciences / B.Sc Microbiology / B.Sc Genetics",
    7201: "B.Sc Physics / Astrophysics / Computational Physics",
    7202: "B.Sc Chemistry / Applied Chemistry",
    7203: "B.Sc Mathematics / Applied Mathematics / Statistics",
    7204: "B.Sc Life Sciences",

    # Cognitive & Behavioural Science (ci == 73)
    7300: "B.Sc Cognitive Science",
    7301: "B.Sc Behavioural Science",
    7302: "B.Sc Neurocognitive Studies / Brain Sciences",

    # Environmental & Nanotechnology (ci == 74)
    7400: "B.Sc Environmental Biotechnology",
    7401: "B.Sc Nanoscience & Nanotechnology",
    7402: "B.Sc Applied Nanotechnology / Environmental Studies",

    # Analytics & Global Studies (ci == 75)
    7500: "B.Sc Biostatistics & Data Science",
    7501: "B.Sc Climate Change & Sustainability",
    7502: "B.Sc Public Health Analytics / Global Health",
}

PCMB_EXAM_MAP = {
    # Medical Degree (ci == 1)
    150: "NEET",
    151: "NEET",
    152: "NEET",
    153: "NEET",
    154: "NEET",
    155: "NEET",
    156: "NEET",

    # Nursing & Health Management (ci == 2)
    250: "NEET / CUET / State Nursing",
    251: "CUET / State Nursing",
    252: "State Paramedical",
    253: "Merit-Based",
    254: "Merit-Based",

    # Diagnostic & Lab Sciences (ci == 3)
    350: "KCET / CUET / State Paramedical",
    351: "CUET / State Paramedical",
    352: "CUET",
    353: "Merit-Based",
    354: "Merit-Based",

    # Vision & Operation Support (ci == 4)
    450: "KCET / CUET",
    451: "CUET",
    452: "State Paramedical",
    453: "Merit-Based",

    # Clinical & Specialized Tech (ci == 5)
    550: "KCET / CUET",
    551: "CUET / State Paramedical",
    552: "CUET",
    553: "Merit-Based",

    # Physical & Occupational Therapy Sciences (ci == 6)
    650: "CUET",
    651: "CUET",
    652: "CUET / State Paramedical",
    653: "Merit-Based",

    # Speech & Audiology (ci == 7)
    750: "CUET",
    751: "CUET",
    752: "Merit-Based",
    753: "Merit-Based",

    # Pharmacy (ci == 8)
    850: "KCET / CUET / State CETs / Merit-Based",
    851: "KCET / CUET / State CETs / Merit-Based",
    852: "State CETs / CUET / Merit-Based",
    853: "State CETs / CUET / Merit-Based",

    # Chemical Technology Courses (ci == 9)
    950: "KCET / CUET / Merit-Based",
    951: "KCET / CUET / Merit-Based",
    952: "CUET / Merit-Based",
    953: "CUET / Merit-Based",
    954: "CUET / Merit-Based",

    # Core & Applied Biotechnology (ci == 10)
    1050: "CUET / KCET / State CETs / Merit-Based",
    1051: "CUET / KCET / State CETs",
    1052: "CUET / KCET",
    1053: "CUET",
    1054: "CUET / Merit-Based",

    # Advanced & Computational Biology (ci == 11)
    1150: "JEE / KCET / COMEDK / CUET / State CETs",
    1151: "JEE (B.Tech) / CUET / KCET / State CETs / Merit-Based",
    1152: "CUET / KCET / Merit-Based",
    1153: "CUET / Merit-Based",

    # Tech & Research-Based Biology (ci == 12)
    1250: "JEE / KCET / COMEDK / CUET",
    1251: "CUET / KCET / Merit-Based",
    1252: "CUET / KCET / Merit-Based",
    1253: "CUET / Merit-Based",

    # BOTANY (Expanded) (ci == 13)
    1350: "CUET / KCET / State CETs / Merit-Based",
    1351: "CUET / KCET / Merit-Based",
    1352: "CUET / Merit-Based",
    1353: "CUET / Merit-Based",

    # Applied Plant Biology (ci == 14)
    1450: "CUET / KCET / State CETs",
    1451: "CUET / KCET",
    1452: "CUET",
    1453: "CUET / Merit-Based",

    # Agriculture-Oriented Botany (ci == 15)
    1550: "CUET / ICAR / State Agriculture CET",
    1551: "CUET / ICAR",
    1552: "CUET / ICAR / State CETs",
    1553: "CUET / Merit-Based",

    # Core Zoology (ci == 16)
    1650: "CUET / KCET / Merit-Based",
    1651: "CUET",
    1652: "CUET",
    1653: "CUET / Merit-Based",

    # Specialized Animal Studies (ci == 17)
    1750: "CUET / KCET / Merit-Based",
    1751: "CUET",
    1752: "CUET",
    1753: "CUET / Merit-Based",

    # Applied & Veterinary-Linked Zoology (ci == 18)
    1850: "CUET / State Veterinary Entrance",
    1851: "CUET / KCET / Merit-Based",
    1852: "CUET / ICAR / State Fisheries Entrance",
    1853: "CUET / Merit-Based",

    # Animal Studies (Applied Biology) (ci == 19)
    1950: "CUET / KCET / State Veterinary Entrance",
    1951: "CUET / KCET",
    1952: "CUET / State Fisheries Entrance",
    1953: "CUET / Merit-Based",

    # Advanced Veterinary Fields (ci == 20)
    2050: "CUET / KCET / State Veterinary Entrance",
    2051: "CUET / KCET",
    2052: "CUET / Merit-Based",

    # Core Veterinary Degrees (ci == 21)
    2150: "NEET (mandatory) / KCET (Vet quota) / CUET",
    2151: "CUET / KCET / State Veterinary Entrance",
    2152: "CUET / Merit-Based",
    2153: "State Paramedical / Merit-Based",

    # Core Agriculture Degrees (ci == 22)
    2250: "ICAR AIEEA / CUET / KCET / State Agriculture Entrance",
    2251: "ICAR / CUET / State Agriculture Entrance",
    2252: "ICAR / CUET / Merit-Based",
    2253: "CUET / Merit-Based",

    # Agri-Tech & Engineering (ci == 23)
    2350: "JEE / KCET / ICAR / CUET",
    2351: "ICAR / CUET / Merit-Based",
    2352: "ICAR / CUET / Merit-Based",
    2353: "CUET / Merit-Based",

    # Agricultural Business & Rural Development (ci == 24)
    2450: "ICAR / CUET / State Agri Biz Entrance",
    2451: "ICAR / CUET / Merit-Based",
    2452: "CUET / Merit-Based",
    2453: "CUET / State Skill Entrance / Merit-Based",

    # Core Forestry (ci == 25)
    2550: "CUET / KCET / State Forest Entrance",
    2551: "CUET / KCET / State Forest Entrance",
    2552: "CUET / Merit-Based",
    2553: "CUET / Merit-Based",

    # Applied & Conservation Forestry (ci == 26)
    2650: "CUET / KCET / State Forest Entrance",
    2651: "CUET / KCET / State Forest Entrance",
    2652: "CUET / Merit-Based",
    2653: "CUET / Merit-Based",

    # Technical Forestry (ci == 27)
    2750: "CUET / State Forest Entrance",
    2751: "CUET / State Forest Entrance",
    2752: "CUET / Merit-Based",

    # Core Environmental Studies (ci == 28)
    2850: "CUET / KCET / COMEDK / Merit-Based",
    2851: "CUET / KCET / Merit-Based",
    2852: "CUET / Merit-Based",

    # Earth & Geosciences (ci == 29)
    2950: "CUET / KCET",
    2951: "CUET / KCET / Merit-Based",
    2952: "CUET / Merit-Based",

    # Environmental Engineering & Tech (ci == 30)
    3050: "JEE / KCET / COMEDK / CUET",
    3051: "JEE / KCET / COMEDK",
    3052: "JEE / KCET / COMEDK / Merit",

    # Applied & Research-Focused Environmental Degrees (ci == 31)
    3150: "CUET / Merit-Based",
    3151: "CUET / KCET / Merit-Based",
    3152: "CUET / State Fisheries Entrance / Merit-Based",

    # Marine Science and AquaCulture (ci == 32)
    3250: "ICAR / CUET / State Fisheries Entrance",
    3251: "ICAR / CUET / State Fisheries Exams",
    3252: "CUET / State Fisheries Entrance / Merit",
    3253: "State Fisheries Entrance / Merit-Based",

    # Geology & Planetary Science (ci == 33)
    3350: "CUET / IISER Aptitude / Merit",
    3351: "CUET / KCET / Merit-Based",
    3352: "CUET / Merit-Based",
    3353: "State Polytechnic CET / Merit-Based",

    # Ocean and Earth system and Space Earth combined (ci == 34)
    3450: "CUET",
    3451: "CUET / Merit-Based",
    3452: "CUET",

    # Core Nutrition (ci == 35)
    3550: "CUET",
    3551: "CUET",
    3552: "CUET",
    3553: "CUET / Merit-Based",

    # Food Technology & Processing (ci == 36)
    3650: "CUET / KCET",
    3651: "CUET / KCET",
    3652: "CUET",
    3653: "KCET (Polytechnic) / Merit-Based",

    # Food Quality & Health Applied Studies (ci == 37)
    3750: "CUET",
    3751: "CUET",
    3752: "CUET / Merit-Based",

    # Core & Applied Psychology (ci == 38)
    3850: "CUET / Merit-Based",
    3851: "CUET / Merit-Based",
    3852: "CUET / Merit-Based",
    3853: "CUET / Merit-Based",

    # Advanced Cognitive Sciences (ci == 39)
    3950: "CUET / Merit-Based",
    3951: "CUET / Merit-Based",
    3952: "CUET / Merit-Based",
    3953: "Merit-Based",

    # Human Development & Research (ci == 40)
    4050: "CUET / Merit-Based",
    4051: "CUET / Merit-Based",
    4052: "CUET / Merit-Based",
    4053: "Merit-Based",

    # Behavioural & Crime Studies (ci == 41)
    4150: "CUET / Merit-Based",
    4151: "CUET / Merit-Based",
    4152: "Merit-Based",

    # Software & Computing Engineering (ci == 42)
    4250: "JEE / KCET / COMEDK / CUET",
    4251: "JEE / KCET / COMEDK",
    4252: "JEE / KCET / COMEDK",
    4253: "CUET / Merit-Based",
    4254: "Polytechnic CET / CUET",

    # AI & ML & Data Tech (ci == 43)
    4350: "JEE / KCET / COMEDK",
    4351: "JEE / KCET / COMEDK",
    4352: "JEE (B.Tech) / CUET (B.Sc)",
    4353: "CUET / Merit-Based",
    4354: "Polytechnic CET",

    # Electronics & Computing Systems (ci == 44)
    4450: "JEE / KCET / COMEDK",
    4451: "JEE / KCET / COMEDK",
    4452: "JEE / KCET / COMEDK",
    4453: "CUET / Merit-Based",
    4454: "Polytechnic CET",

    # Computer Applications & Sciences (ci == 45)
    4550: "CUET / Merit-Based",
    4551: "CUET / KCET (some states)",
    4552: "CUET / Merit-Based",
    4553: "Polytechnic CET / Merit",

    # Data & Analytics Sciences (ci == 46)
    4650: "JEE / KCET / COMEDK",
    4651: "JEE / KCET / COMEDK",
    4652: "CUET / Christ / Jain",
    4653: "CUET / Merit-Based",
    4654: "CUET / Merit-Based",

    # Hardware–Software Hybrid (ci == 47)
    4750: "JEE / KCET / COMEDK",
    4751: "JEE / KCET / COMEDK",
    4752: "JEE / KCET",
    4753: "JEE / KCET",
    4754: "Polytechnic CET",

    # Core Engineering (ci == 48)
    4850: "JEE / KCET / COMEDK",
    4851: "JEE / KCET / COMEDK",
    4852: "JEE / KCET / COMEDK",
    4853: "CUET / Polytechnic CET",
    4854: "Polytechnic CET",

    # Electrical and Electronics & Instrumentation (ci == 49)
    4950: "JEE / KCET / COMEDK",
    4951: "JEE / KCET / COMEDK",
    4952: "JEE / KCET / COMEDK",
    4953: "Polytechnic CET",
    4954: "Polytechnic CET",

    # Engineering & Aerospace (ci == 50)
    5050: "JEE / KCET / AME CET",
    5051: "JEE / KCET",
    5052: "JEE / KCET",
    5053: "AME CET / Polytechnic CET",

    # Aviation Science (ci == 51)
    5150: "DGCA / CUET",
    5151: "CUET / DGCA",
    5152: "DGCA / College-Based",

    # Pilot & Aviation Operation (ci == 52)
    5250: "DGCA (Mandatory)",
    5251: "DGCA / AME CET",
    5252: "DGCA",

    # Space & Astronomy (ci == 53)
    5350: "IISER / CUET",
    5351: "IISER / CUET / JEE",
    5352: "JEE / JEE Advanced",
    5353: "JEE",
    5354: "CUET / Merit-Based",

    # Architecture & Design (ci == 54)
    5450: "NATA / JEE Paper-2 / KCET (seat allotment)",
    5451: "CUET / NATA",
    5452: "UCEED / CEED / NID",
    5453: "Polytechnic CET / Merit-Based",

    # Design Streams (ci == 55)
    5550: "NID / UCEED / CEED / CUET",
    5551: "NIFT / UCEED / CEED",
    5552: "NID / CUET / College-Based",
    5553: "Merit-Based / College Tests",

    # Business & Startups (ci == 56)
    5650: "CUET / SET / NPAT / Christ / Jain",
    5651: "CUET / SET / NPAT / Christ / Jain",
    5652: "CUET / SET / NPAT",
    5653: "Merit-Based",

    # Commerce & Accounts (ci == 57)
    5750: "CUET / SET / NPAT / Christ / Jain",
    5751: "CUET / SET / NPAT",
    5752: "CUET / Merit / NPAT",
    5753: "Merit-Based",

    # Professional Management (ci == 58)
    5850: "CUET / SET / NPAT",
    5851: "CUET / SET / NPAT",
    5852: "CUET / Merit / NPAT",
    5853: "Merit-Based",

    # Economics & Commerce (ci == 59)
    5950: "CUET",
    5951: "CUET",
    5952: "Merit-Based",

    # Law & Legal Studies (ci == 60)
    6050: "CLAT / AILET / LSAT / CUET Law",
    6051: "CLAT / LSAT / CUET Law",
    6052: "CUET Law / Merit-Based",
    6053: "Merit-Based",

    # Government Civil Services & Public Administration (ci == 61)
    6150: "CUET",
    6151: "CUET / Merit",
    6152: "Merit-Based",

    # Social Sciences (ci == 62)
    6250: "CUET",
    6251: "CUET / Merit",
    6252: "Merit-Based",

    # Liberal Arts & Human Studies (ci == 63)
    6350: "CUET",
    6351: "CUET",
    6352: "CUET / Merit",
    6353: "Merit-Based",

    # Defence Technology (ci == 64)
    6450: "NDA / CDS / AFCAT",
    6451: "NDA / AFCAT / Navy",
    6452: "JEE / NDA (Tech Entry)",
    6453: "Polytechnic CET / Merit-Based",

    # Military Studies (ci == 65)
    6550: "NDA / CDS / Navy",
    6551: "Merit-Based / NCC Entry Route",
    6552: "Merit-Based",

    # Armed Forces Training Tracks (ci == 66)
    6650: "NDA",
    6651: "CDS / Air Force / Navy",
    6652: "NCC Entry / Merit-Based PT Tests",

    # Hospitality & Tourism (ci == 67)
    6750: "NCHMCT JEE / CUET",
    6751: "CUET / SET / Symbiosis",
    6752: "CUET / College-Based",
    6753: "Merit-Based",

    # media and communication (ci == 68)
    6850: "CUET / SET / Symbiosis",
    6851: "CUET / College-Based",
    6852: "CUET / Merit-Based",
    6853: "Merit-Based",

    # Social Studies & Humanities (ci == 69)
    6950: "CUET",
    6951: "CUET",
    6952: "CUET",
    6953: "Merit-Based",

    # Integrated Teaching Degrees (ci == 70)
    7050: "CUET / State B.Ed CET",
    7051: "CUET / State B.Ed CET",
    7052: "CUET / Merit-Based",
    7053: "State Entrance / Merit-Based",

    # Early Childhood Teaching (ci == 71)
    7150: "CUET / Merit",
    7151: "Merit-Based",

    # teaching / Research (ci == 72)
    7250: "CUET",
    7251: "CUET",
    7252: "CUET",
    7253: "CUET",
    7254: "CUET",

    # Cognitive & Behavioural Science (ci == 73)
    7350: "CUET",
    7351: "CUET",
    7352: "CUET / Merit-Based",

    # Environmental & Nanotechnology (ci == 74)
    7450: "CUET",
    7451: "CUET",
    7452: "CUET / Merit-Based",

    # Analytics & Global Studies (ci == 75)
    7550: "CUET",
    7551: "CUET",
    7552: "CUET / Merit-Based",
}

# ---------------- PCMB PREDICT VIEW ----------------
@csrf_exempt
def puc_predict(request):

    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=400)

    try:
        data = json.loads(request.body)

        if data.get("category") != "PU" or data.get("Cycle") != "PCMB":
            return JsonResponse({"error": "Unsupported category/cycle"}, status=400)

        if PCMB_MODEL_REC is None or PCMB_MODEL_EXAM is None:
            return JsonResponse({"error": "Models not loaded"}, status=500)

        required = ["Physics", "Chemistry", "Mathematics", "Biology", "English", "InterestedField"]
        missing = [x for x in required if x not in data]

        if missing:
            return JsonResponse({"error": f"Missing fields: {missing}"}, status=400)

        physics = int(data["Physics"])
        chemistry = int(data["Chemistry"])
        maths = int(data["Mathematics"])
        biology = int(data["Biology"])
        english = int(data["English"])
        interested_id = int(data["InterestedField"])

        df_in = pd.DataFrame([[
            physics, chemistry, maths, biology, english, interested_id
        ]], columns=["Physics", "Chemistry", "Mathematics", "Biology", "English", "CareerInterest"])

        # Predict
        rec_pred = PCMB_MODEL_REC.predict(df_in)[0]
        exam_pred = PCMB_MODEL_EXAM.predict(df_in)[0]

        # Convert numpy → int
        rec_pred = int(rec_pred)
        exam_pred = int(exam_pred)

        # DEBUG PRINTS (Console)
        print("INPUT →", df_in.values.tolist())
        print("RECOMMENDATION →", rec_pred)
        print("EXAM →", exam_pred)

        # EXTRA DEBUG IN RESPONSE
        degree_text = PCMB_DEGREE_MAP.get(rec_pred, "Unknown Degree")
        exam_text = PCMB_EXAM_MAP.get(exam_pred, "Unknown Exam")

        return JsonResponse({
            "Recommended Degree": degree_text,
            "Suitable Exam": exam_text
        })


    except Exception as e:
        traceback.print_exc()
        return JsonResponse({"error": str(e)}, status=500)








# ---------------- PCMC MODELS (Load once at server start) ----------------

PCMC_BASE_PATH = os.path.join(BASE_DIR, "data", "datasets", "12th", "PCMC")

try:
    PCMC_MODEL_RECOMMEND = joblib.load(os.path.join(PCMC_BASE_PATH, "model_recommendation.pkl"))
    PCMC_ENC_CAREER = joblib.load(os.path.join(PCMC_BASE_PATH, "encoder_careerinterest.pkl"))
    PCMC_ENC_RECOMMEND = joblib.load(os.path.join(PCMC_BASE_PATH, "encoder_recommendation.pkl"))
    PCMC_EXAM_MAPPING = joblib.load(os.path.join(PCMC_BASE_PATH, "exam_mapping.pkl"))

    print("PCMC models loaded successfully at startup.")
except Exception as e:
    print("PCMC model load error:", e)
    PCMC_MODEL_RECOMMEND = None
    PCMC_ENC_CAREER = None
    PCMC_ENC_RECOMMEND = None
    PCMC_EXAM_MAPPING = None

#PCMC
@csrf_exempt
def puc_predict_pcmc(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method."})

    try:
        # Check model availability
        if not PCMC_MODEL_RECOMMEND or not PCMC_ENC_CAREER or not PCMC_ENC_RECOMMEND or not PCMC_EXAM_MAPPING:
            return JsonResponse({"error": "PCMC models not loaded properly."})

        data = json.loads(request.body)

        # Validate category & cycle
        if data.get("category") != "PU" or data.get("Cycle") != "PCMC":
            return JsonResponse({"error": "Only Science → PCMC supported."})

        # Normalize keys
        data_lower = {k.lower(): v for k, v in data.items()}

        # Required subjects (training order)
        subjects = ["Physics", "Chemistry", "Maths", "ComputerScience", "English"]
        features = []

        for sub in subjects:
            key = sub.lower()
            val = data_lower.get(key, 33)

            try:
                val = int(val)
                val = max(33, min(100, val))
            except:
                val = 33

            features.append(val)

        # Career Interest encoding
        ci = data.get("CareerInterest") or data.get("careerinterest") or ""

        if ci in PCMC_ENC_CAREER.classes_:
            ci_encoded = int(PCMC_ENC_CAREER.transform([ci])[0])
        else:
            ci_encoded = 0

        features.append(ci_encoded)

        # Make DataFrame
        df = pd.DataFrame([features], columns=[
            "Physics", "Chemistry", "Maths", "ComputerScience", "English", "CareerInterest"
        ])

        # Predict
        pred_encoded = PCMC_MODEL_RECOMMEND.predict(df)[0]
        recommended_degree = PCMC_ENC_RECOMMEND.inverse_transform([pred_encoded])[0]

        exams = PCMC_EXAM_MAPPING.get(ci, "No exam data found")

        # Debug print
        print("\n----- PCMC DEBUG -----")
        print("Input:", data)
        print("Processed Features:", features)
        print("Career Encoded:", ci_encoded)
        print("Predicted Degree:", recommended_degree)
        print("Exam:", exams)
        print("----------------------\n")

        return JsonResponse({
            "recommendation": {
                "Recommended Degree": recommended_degree,
                "Suitable Exams": exams
            }
        })

    except Exception as e:
        print("PCMC Error:", e)
        return JsonResponse({"error": str(e)})






#PCM
# ---------------- PCM MODELS (Load once at server start) ----------------

PCM_BASE_PATH = os.path.join(BASE_DIR, "data", "datasets", "12th", "PCM")

try:
    PCM_MODEL_REC = pickle.load(open(os.path.join(PCM_BASE_PATH, "pcm_rec_model.pkl"), "rb"))
    PCM_MODEL_EXAM = pickle.load(open(os.path.join(PCM_BASE_PATH, "pcm_exam_model.pkl"), "rb"))

    print("PCM models loaded successfully.")
except Exception as e:
    print("PCM model load error:", e)
    PCM_MODEL_REC = None
    PCM_MODEL_EXAM = None

PCM_DEGREE_MAP = {
    # Software & Computing Engineering (ci == 42)
    4200: "B.E/B.Tech Computer Science & Engineering (CSE)",
    4201: "B.E/B.Tech Information Science & Engineering / B.Tech Software Engineering",
    4202: "B.E/B.Tech Information Technology / B.Tech Computer Systems Engineering",
    4203: "B.Sc Computer Science / BCA (Advanced Track)",
    4204: "BCA General / Diploma in Computer Engineering",

    # AI & ML & Data Tech (ci == 43)
    4300: "B.Tech AI & Data Science / Machine Learning",
    4301: "B.Tech Information Science",
    4302: "B.Tech Data Science / B.Sc Data Science (Advanced)",
    4303: "B.Sc Artificial Intelligence / BCA AI & Data Analytics",
    4304: "Diploma in AI Tools / Data Operations",

    # Electronics & Computing Systems (ci == 44)
    4400: "B.E/B.Tech Electronics & Communication Engineering (ECE)",
    4401: "B.Tech Telecommunication Engineering",
    4402: "B.Tech Mechatronics / Robotics Engineering",
    4403: "B.Sc Electronics / B.Sc Mechatronics",
    4404: "Diploma in Electronics / Mechatronics",

    # Computer Applications & Sciences (ci == 45)
    4500: "BCA",
    4501: "B.Sc Computer Science",
    4502: "B.Sc Information Technology",
    4503: "Diploma in Computer Applications",

    # Data & Analytics Sciences (ci == 46)
    4600: "B.Tech AI & Data Analytics",
    4601: "B.Tech Data Science & Engineering",
    4602: "B.Sc Business Analytics",
    4603: "B.Sc Statistics / Applied Statistics",
    4604: "BBA Business Analytics / Diploma in Data Operations",

    # Hardware–Software Hybrid (ci == 47)
    4700: "B.Tech Electronics & Computer Engineering",
    4701: "B.Tech Mechatronics Engineering",
    4702: "B.Tech Robotics / Automation / IoT Engineering",
    4703: "B.Tech Embedded Systems",
    4704: "Diploma in Robotics / Automation",

    # Core Engineering (ci == 48)
    4800: "B.Tech Mechanical Engineering",
    4801: "B.Tech Civil Engineering / B.Tech Industrial Engineering",
    4802: "B.Tech Automobile Engineering / Manufacturing Engineering",
    4803: "B.Sc Mechanical Systems / Diploma in Mechanical",
    4804: "Diploma in Civil / Mechanical / Production",

    # Electrical and Electronics & Instrumentation (ci == 49)
    4900: "B.Tech Electrical & Electronics Engineering (EEE)",
    4901: "B.Tech Electronics & Communication Engineering (ECE)",
    4902: "B.Tech Instrumentation Engineering / Control Systems",
    4903: "Diploma in Electrical / Electronics",
    4904: "Diploma in Instrumentation Technology",

    # Engineering & Aerospace (ci == 50)
    5000: "B.Tech Aeronautical Engineering",
    5001: "B.Tech Aerospace Engineering",
    5002: "B.Tech Avionics",
    5003: "Diploma in Aviation Engineering Technology",

    # Aviation Science (ci == 51)
    5100: "B.Sc Aviation",
    5101: "B.Sc Air Traffic Management",
    5102: "Diploma in Airport & Cabin Crew Management",

    # Pilot & Aviation Operation (ci == 52)
    5200: "Commercial Pilot License (CPL)",
    5201: "Aircraft Maintenance Engineering (AME)",
    5202: "Ground & Dispatcher Courses",

    # Space & Astronomy (ci == 53)
    5300: "B.Sc Space Science",
    5301: "B.Sc Astronomy / Astrophysics",
    5302: "B.Tech Aerospace Engineering",
    5303: "B.Tech Avionics / Space Technology",
    5304: "B.Sc Physics (Astronomy Specialization)",

    # Architecture & Design (ci == 54)
    5400: "B.Arch",
    5401: "B.Plan",
    5402: "B.Des Interior Architecture / Spatial Design",
    5403: "Diploma in Architectural Drafting / CAD Design",

    # Design Streams (ci == 55)
    5500: "B.Des Product Design / UI-UX / Interaction Design",
    5501: "B.Des Fashion Design / Visual Communication",
    5502: "B.Des Animation / Game Design / VFX",
    5503: "B.Sc Animation & Multimedia / Diploma Graphic Design",

    # Business & Startups (ci == 56)
    5600: "BBA (Finance / Marketing / HR)",
    5601: "BBA Entrepreneurship / International Business",
    5602: "BBA Business Analytics / Retail",
    5603: "Diploma in Business Administration",

    # Commerce & Accounts (ci == 57)
    5700: "B.Com Accounting & Finance / Banking",
    5701: "B.Com Economics / Finance Markets",
    5702: "B.Com E-Commerce / Computer Applications",
    5703: "Diploma in Accounting & Finance",

    # Professional Management (ci == 58)
    5800: "BMS (Bachelor of Management Studies)",
    5801: "BBA International Business / Logistics",
    5802: "BBA Supply Chain / Operations",
    5803: "Diploma in Management Studies",

    # Economics & Commerce (ci == 59)
    5900: "BA Economics / B.Sc Economics",
    5901: "B.Com Economics",
    5902: "B.Com General / BA Social Science",

    # Law & Legal Studies (ci == 60)
    6000: "BA LL.B",
    6001: "BBA LL.B",
    6002: "B.Com LL.B",
    6003: "Diploma in Paralegal Practice",

    # Government Civil Services & Public Administration (ci == 61)
    6100: "BA Political Science",
    6101: "BA Public Administration / Governance",
    6102: "Diploma in Political Studies",

    # Social Sciences (ci == 62)
    6200: "BA Sociology",
    6201: "BA History / Social Work",
    6202: "BA Humanities / Liberal Arts",

    # Liberal Arts & Human Studies (ci == 63)
    6300: "BA Sociology / Psychology / English Literature",
    6301: "BA Political Science / Social Work / Philosophy",
    6302: "BA History / Humanities",
    6303: "Diploma in Liberal Arts / Social Studies",

    # Defence Technology (ci == 64)
    6400: "B.Tech Defence Technology",
    6401: "B.Tech Military / Armament Engineering",
    6402: "B.Tech Aerospace Engineering",
    6403: "Diploma in Defence Mechatronics",

    # Military Studies (ci == 65)
    6500: "B.Sc Military Science",
    6501: "B.Sc Defence Studies",
    6502: "B.Sc Strategic & National Security Studies",

    # Armed Forces Training Tracks (ci == 66)
    6600: "NDA Integrated Program",
    6601: "Defence Management / Cadet Training",
    6602: "NCC Officer Track / Physical Training",

    # Hospitality & Tourism (ci == 67)
    6700: "BHM (Bachelor of Hotel Management)",
    6701: "BBA Hospitality & Tourism / B.Sc Hospitality",
    6702: "B.Sc Travel & Tourism / Tourism Studies",
    6703: "Diploma in Hotel Management / Tourism Operations",

    # media and communication (ci == 68)
    6800: "BA Journalism / BA Media Studies",
    6801: "B.Sc Visual Communication / BA Digital Media",
    6802: "BA Film & TV Production / Scriptwriting",
    6803: "Diploma in Journalism / Photography / Editing",

    # Social Studies & Humanities (ci == 69)
    6900: "BFA / BA Performing Arts",
    6901: "BA Theatre / Music / Dance",
    6902: "BA Visual Arts / Animation Arts",
    6903: "Diploma in Creative Arts / Music Production",




    # Sports Science & Fitness (ci == 70)
    7000: "B.Sc Sports Science / Sports Medicine",
    7001: "B.Sc Sports Analytics / Exercise Science",
    7002: "B.Sc Fitness Technology",
    7003: "Diploma in Fitness / Sports Coaching",

    # Physical Education (ci == 71)
    7100: "B.P.Ed (Bachelor of Physical Education)",
    7101: "B.P.E.S (Bachelor of Physical Education & Sports)",
    7102: "Diploma in Sports Training / Yoga",

    # Sports Management (ci == 72)
    7200: "BBA Sports Management",
    7201: "B.Sc Sports Business / Event Management",
    7202: "Diploma in Sports Management",
    7203: "Certificate in Sports Administration",    

    # Teaching (ci == 73)
    7301: "B.Sc Physics / Astrophysics / Computational Physics",
    7302: "B.Sc Chemistry / Applied Chemistry",
    7303: "B.Sc Mathematics / Applied Mathematics / Statistics",
    7304: "Integrated B.Sc + B.Ed (Physics / Chemistry / Maths)",

    # Research (ci == 74)
    7401: "B.Sc Physics / Astrophysics / Research Track",
    7402: "B.Sc Chemistry / Applied Chemistry (Research Track)",
    7403: "B.Sc Mathematics / Statistics / Research Track",
    7404: "Integrated B.Sc + Research Program",

    # Analytics & Global Studies (ci == 75)
    7500: "B.Sc Biostatistics & Data Science",
    7501: "B.Sc Climate Change & Sustainability",
    7502: "B.Sc Public Health Analytics / Global Health",
}

PCM_EXAM_MAP = {
    # Software & Computing Engineering (ci == 42)
    4250: "JEE / KCET / COMEDK / CUET",
    4251: "JEE / KCET / COMEDK",
    4252: "JEE / KCET / COMEDK",
    4253: "CUET / Merit-Based",
    4254: "Polytechnic CET / CUET",

    # AI & ML & Data Tech (ci == 43)
    4350: "JEE / KCET / COMEDK",
    4351: "JEE / KCET / COMEDK",
    4352: "JEE (B.Tech) / CUET (B.Sc)",
    4353: "CUET / Merit-Based",
    4354: "Polytechnic CET",

    # Electronics & Computing Systems (ci == 44)
    4450: "JEE / KCET / COMEDK",
    4451: "JEE / KCET / COMEDK",
    4452: "JEE / KCET / COMEDK",
    4453: "CUET / Merit-Based",
    4454: "Polytechnic CET",

    # Computer Applications & Sciences (ci == 45)
    4550: "CUET / Merit-Based",
    4551: "CUET / KCET (some states)",
    4552: "CUET / Merit-Based",
    4553: "Polytechnic CET / Merit",

    # Data & Analytics Sciences (ci == 46)
    4650: "JEE / KCET / COMEDK",
    4651: "JEE / KCET / COMEDK",
    4652: "CUET / Christ / Jain",
    4653: "CUET / Merit-Based",
    4654: "CUET / Merit-Based",

    # Hardware–Software Hybrid (ci == 47)
    4750: "JEE / KCET / COMEDK",
    4751: "JEE / KCET / COMEDK",
    4752: "JEE / KCET",
    4753: "JEE / KCET",
    4754: "Polytechnic CET",

    # Core Engineering (ci == 48)
    4850: "JEE / KCET / COMEDK",
    4851: "JEE / KCET / COMEDK",
    4852: "JEE / KCET / COMEDK",
    4853: "CUET / Polytechnic CET",
    4854: "Polytechnic CET",

    # Electrical and Electronics & Instrumentation (ci == 49)
    4950: "JEE / KCET / COMEDK",
    4951: "JEE / KCET / COMEDK",
    4952: "JEE / KCET / COMEDK",
    4953: "Polytechnic CET",
    4954: "Polytechnic CET",

    # Engineering & Aerospace (ci == 50)
    5050: "JEE / KCET / AME CET",
    5051: "JEE / KCET",
    5052: "JEE / KCET",
    5053: "AME CET / Polytechnic CET",

    # Aviation Science (ci == 51)
    5150: "DGCA / CUET",
    5151: "CUET / DGCA",
    5152: "DGCA / College-Based",

    # Pilot & Aviation Operation (ci == 52)
    5250: "DGCA (Mandatory)",
    5251: "DGCA / AME CET",
    5252: "DGCA",

    # Space & Astronomy (ci == 53)
    5350: "IISER / CUET",
    5351: "IISER / CUET / JEE",
    5352: "JEE / JEE Advanced",
    5353: "JEE",
    5354: "CUET / Merit-Based",

    # Architecture & Design (ci == 54)
    5450: "NATA / JEE Paper-2 / KCET (seat allotment)",
    5451: "CUET / NATA",
    5452: "UCEED / CEED / NID",
    5453: "Polytechnic CET / Merit-Based",

    # Design Streams (ci == 55)
    5550: "NID / UCEED / CEED / CUET",
    5551: "NIFT / UCEED / CEED",
    5552: "NID / CUET / College-Based",
    5553: "Merit-Based / College Tests",

    # Business & Startups (ci == 56)
    5650: "CUET / SET / NPAT / Christ / Jain",
    5651: "CUET / SET / NPAT / Christ / Jain",
    5652: "CUET / SET / NPAT",
    5653: "Merit-Based",

    # Commerce & Accounts (ci == 57)
    5750: "CUET / SET / NPAT / Christ / Jain",
    5751: "CUET / SET / NPAT",
    5752: "CUET / Merit / NPAT",
    5753: "Merit-Based",

    # Professional Management (ci == 58)
    5850: "CUET / SET / NPAT",
    5851: "CUET / SET / NPAT",
    5852: "CUET / Merit / NPAT",
    5853: "Merit-Based",

    # Economics & Commerce (ci == 59)
    5950: "CUET",
    5951: "CUET",
    5952: "Merit-Based",

    # Law & Legal Studies (ci == 60)
    6050: "CLAT / AILET / LSAT / CUET Law",
    6051: "CLAT / LSAT / CUET Law",
    6052: "CUET Law / Merit-Based",
    6053: "Merit-Based",

    # Government Civil Services & Public Administration (ci == 61)
    6150: "CUET",
    6151: "CUET / Merit",
    6152: "Merit-Based",

    # Social Sciences (ci == 62)
    6250: "CUET",
    6251: "CUET / Merit",
    6252: "Merit-Based",

    # Liberal Arts & Human Studies (ci == 63)
    6350: "CUET",
    6351: "CUET",
    6352: "CUET / Merit",
    6353: "Merit-Based",

    # Defence Technology (ci == 64)
    6450: "NDA / CDS / AFCAT",
    6451: "NDA / AFCAT / Navy",
    6452: "JEE / NDA (Tech Entry)",
    6453: "Polytechnic CET / Merit-Based",

    # Military Studies (ci == 65)
    6550: "NDA / CDS / Navy",
    6551: "Merit-Based / NCC Entry Route",
    6552: "Merit-Based",

    # Armed Forces Training Tracks (ci == 66)
    6650: "NDA",
    6651: "CDS / Air Force / Navy",
    6652: "NCC Entry / Merit-Based PT Tests",

    # Hospitality & Tourism (ci == 67)
    6750: "NCHMCT JEE / CUET",
    6751: "CUET / SET / Symbiosis",
    6752: "CUET / College-Based",
    6753: "Merit-Based",

    # media and communication (ci == 68)
    6850: "CUET / SET / Symbiosis",
    6851: "CUET / College-Based",
    6852: "CUET / Merit-Based",
    6853: "Merit-Based",

    # Social Studies & Humanities (ci == 69)
    6950: "CUET",
    6951: "CUET",
    6952: "CUET",
    6953: "Merit-Based",

    # Exams for ci == 70
    7050: "CUET",
    7051: "CUET",
    7052: "Merit-Based",
    7053: "Merit-Based",

    # Exams for ci == 71
    7150: "CUET",
    7151: "CUET",
    7152: "Merit-Based",

    # Exams for ci == 72
    7250: "CUET",
    7251: "CUET",
    7252: "Merit-Based",
    7253: "Merit-Based",

    # Exams for ci == 73
    7351: "CUET / IISER",
    7352: "CUET",
    7353: "CUET / ISI",
    7354: "CUET",

    # Exams for ci == 74
    7451: "CUET / IISER",
    7452: "CUET",
    7453: "CUET / ISI",
    7454: "CUET",

    # Exams for ci == 75
    7550: "CUET",
    7551: "CUET",
    7552: "CUET / Merit-Based",

}

@csrf_exempt
def puc_predict_pcm(request):

    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=400)

    try:
        data = json.loads(request.body)

        if data.get("category") != "PU" or data.get("Cycle") != "PCM":
            return JsonResponse({"error": "Only PU → Science → PCM supported."}, status=400)

        if PCM_MODEL_REC is None or PCM_MODEL_EXAM is None:
            return JsonResponse({"error": "PCM models not loaded"}, status=500)

        required_fields = ["Physics", "Chemistry", "Mathematics", "English", "InterestedField"]
        missing = [x for x in required_fields if x not in data]

        if missing:
            return JsonResponse({"error": f"Missing fields: {missing}"}, status=400)

        physics = int(data["Physics"])
        chemistry = int(data["Chemistry"])
        maths = int(data["Mathematics"])
        english = int(data["English"])
        interested = int(data["InterestedField"])

        df_in = pd.DataFrame([[physics, chemistry, maths, english, interested]],
            columns=["Physics", "Chemistry", "Mathematics", "English", "CareerInterest"]
        )

        rec_code = int(PCM_MODEL_REC.predict(df_in)[0])
        exam_code = int(PCM_MODEL_EXAM.predict(df_in)[0])

        #  convert code → text
        degree_text = PCM_DEGREE_MAP.get(rec_code, "Unknown Degree")
        exam_text = PCM_EXAM_MAP.get(exam_code, "Unknown Exam")
        print("\n---- PCM DEBUG ----")
        print("Marks:")
        print(" Physics:", physics)
        print(" Chemistry:", chemistry)
        print(" Maths:", maths)
        print(" English:", english)
        print(" CareerInterest (ID):", interested)

        print("\nPredictions:")
        print(" Degree Code:", rec_code, "→", degree_text)
        print(" Exam Code:", exam_code, "→", exam_text)
        print("--------------------\n")
        return JsonResponse({
            "Recommended Degree": degree_text,
            "Suitable Exam": exam_text
        })

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)







#PCM
# ---------------- PCM MODELS (Load once at server start) ----------------

PCB_BASE_PATH = os.path.join(BASE_DIR, "data", "datasets", "12th", "PCB")

try:


    PCB_MODEL_REC = pickle.load(open(os.path.join(PCB_BASE_PATH, "pcb_rec_model.pkl"), "rb"))
    PCB_MODEL_EXAM = pickle.load(open(os.path.join(PCB_BASE_PATH,"pcb_exam_model.pkl"), "rb"))

except Exception as e:
    print("PCB model load error:", e)
    PCB_MODEL_REC = None
    PCB_MODEL_EXAM = None

PCB_DEGREE_MAP = {
    # Medical & Allied Health (ci == 1)
    100: "MBBS (Medicine & Surgery)",
    101: "BDS (Dental Surgery)",
    102: "BAMS (Ayurvedic Medicine)",
    103: "BHMS (Homeopathic Medicine)",
    104: "BNYS (Naturopathy & Yogic Sciences)",
    105: "BUMS (Unani Medicine)",
    106: "Not Eligible for Govt Seat",

    # Nursing & Health Management (ci == 2)
    200: "B.Sc Nursing",
    201: "B.Sc Public Health",
    202: "B.Sc Allied Health Sciences",
    203: "B.Sc Health Administration",
    204: "B.Sc Hospital Management",

    # Diagnostic & Lab Sciences (ci == 3)
    300: "B.Sc Medical Laboratory Technology (MLT)",
    301: "B.Sc Radiology & Imaging Tech",
    302: "B.Sc Medical Imaging Technology",
    303: "B.Sc Medical Record Science",
    304: "Diploma in Lab Technology (DMLT)",

    # Vision & Operation Support (ci == 4)
    400: "B.Sc Optometry",
    401: "B.Sc Ophthalmic Techniques",
    402: "B.Sc Operation Theatre Technology (OTT)",
    403: "Diploma in Ophthalmic Assistant",

    # Clinical & Specialized Tech (ci == 5)
    500: "B.Sc Cardiac Care / Perfusion Technology",
    501: "B.Sc Dialysis Technology / Critical Care",
    502: "B.Sc Emergency & Trauma Care",
    503: "B.Sc Respiratory Therapy",

    # Physical & Occupational Therapy Sciences (ci == 6)
    600: "BPT (Bachelor of Physiotherapy)",
    601: "BOT (Bachelor of Occupational Therapy)",
    602: "B.Sc Rehabilitation Science",
    603: "Diploma in Physiotherapy",

    # Speech & Audiology (ci == 7)
    700: "BASLP (Audiology & Speech Language Pathology)",
    701: "B.Sc Speech & Hearing",
    702: "B.Sc Special Education (Hearing Impairment)",
    703: "Diploma in Hearing Language & Speech (DHLS)",

    # Pharmacy (ci == 8)
    800: "B.Pharm (Bachelor of Pharmacy)",
    801: "Pharm.D (Doctor of Pharmacy - 6 Years)",
    802: "D.Pharm (Diploma in Pharmacy)",
    803: "B.Sc Pharmaceutical Science",

    # Chemical Technology Courses (ci == 9)
    900: "B.Sc Pharmaceutical Chemistry",
    901: "B.Sc Analytical Chemistry",
    902: "B.Sc Clinical Research",
    903: "B.Sc Industrial Chemistry",
    904: "B.Sc General Chemistry",

    # Core & Applied Biotechnology (ci == 10)
    1000: "B.Sc Biotechnology",
    1001: "B.Sc Microbiology / Biochemistry",
    1002: "B.Sc Genetics",
    1003: "B.Sc Life Sciences",
    1004: "B.Sc Biological Sciences",

    # Advanced & Computational Biology (ci == 11)
    1100: "B.Sc Bioinformatics",
    1101: "B.Sc Biophysics",
    1102: "B.Sc Computational Biology",

    # Tech & Research-Based Biology (ci == 12)
    1200: "B.Tech Biotechnology",
    1201: "BS-MS Dual Degree (Biological Sciences)",
    1202: "B.Sc Biomedical Science",
    1203: "B.Sc Research (Biology)",

    # Botany (Expanded) (ci == 13)
    1300: "B.Sc Botany (Hons)",
    1301: "B.Sc Plant Science",
    1302: "B.Sc Applied Botany",
    1303: "B.Sc Botany (General)",

    # Applied Plant Biology (ci == 14)
    1400: "B.Sc Plant Biotechnology",
    1401: "B.Sc Plant Genetics",
    1402: "B.Sc Plant Pathology",
    1403: "B.Sc Herbal Science",

    # Agriculture-Oriented Botany (ci == 15)
    1500: "B.Sc Agriculture",
    1501: "B.Sc Horticulture",
    1502: "B.Sc Sericulture",
    1503: "B.Sc Floriculture",

    # Core Zoology (ci == 16)
    1600: "B.Sc Zoology (Hons)",
    1601: "B.Sc Animal Biology",
    1602: "B.Sc Advanced Zoology",
    1603: "B.Sc Zoology (General)",

    # Specialized Animal Studies (ci == 17)
    1700: "B.Sc Wildlife Biology",
    1701: "B.Sc Animal Physiology",
    1702: "B.Sc Ecology & Evolution",
    1703: "B.Sc Field Biology",

    # Applied & Veterinary-Linked Zoology (ci == 18)
    1800: "B.V.Sc (Veterinary Science)",
    1801: "B.Sc Animal Biotechnology",
    1802: "B.Sc Fisheries Science (B.F.Sc)",
    1803: "Diploma in Animal Husbandry",

    # Animal Studies (Applied Biology) (ci == 19)
    1900: "B.Sc Animal Husbandry & Dairying",
    1901: "B.Tech Dairy Technology",
    1902: "B.Sc Poultry Science",
    1903: "B.Sc Farm Science",

    # Advanced Veterinary Fields (ci == 20)
    2000: "B.V.Sc & A.H (Animal Husbandry)",
    2001: "B.Sc Veterinary Microbiology",
    2002: "B.Sc Livestock Management",

    # Core Veterinary Degrees (ci == 21)
    2100: "B.V.Sc (Bachelor of Veterinary Science)",
    2101: "B.Sc Veterinary Nursing",
    2102: "Diploma in Veterinary Pharmacy",
    2103: "Certificate in Animal Welfare",

    # Core Agriculture Degrees (ci == 22)
    2200: "B.Sc (Hons) Agriculture",
    2201: "B.Sc Horticulture",
    2202: "B.Sc Sericulture",
    2203: "B.Sc Community Science",

    # Agri-Tech & Engineering (ci == 23)
    2300: "B.Tech Agriculture Engineering",
    2301: "B.Tech Food Technology",
    2302: "B.Sc Crop Physiology",

    # Agricultural Business & Rural Development (ci == 24)
    2400: "B.Sc Agribusiness Management",
    2401: "B.Sc Agricultural Marketing & Cooperation",
    2402: "B.Sc Rural Development",
    2403: "Diploma in Agriculture Extension",

    # Core Forestry (ci == 25)
    2500: "B.Sc Forestry",
    2501: "B.Sc Forest Products & Utilization",
    2502: "B.Sc Tree Improvement & Genetic Resources",
    2503: "B.Sc Agroforestry",

    # Applied & Conservation Forestry (ci == 26)
    2600: "B.Sc Silviculture",
    2601: "B.Sc Wildlife Management",
    2602: "B.Sc Forest Resource Management",
    2603: "Certificate in Forest Guard Training",

    # Technical Forestry (ci == 27)
    2700: "B.Sc Wood Science & Tech",
    2701: "B.Sc Environmental Forestry",
    2702: "Diploma in Wood Technology",

    # Core Environmental Studies (ci == 28)
    2800: "B.Sc Environmental Science",
    2801: "B.Sc Ecology",
    2802: "B.Sc Environmental Management",

    # Earth & Geosciences (ci == 29)
    2900: "B.Sc Geology",
    2901: "B.Sc Earth Science",
    2902: "B.Sc Geography",

    # Environmental Engineering & Tech (ci == 30)
    3000: "B.Tech Environmental Engineering",
    3001: "B.Sc Sustainable Energy",
    3002: "Diploma in Environmental Engineering",

    # Applied & Research Environmental Degrees (ci == 31)
    3100: "BS-MS Earth & Environmental Science",
    3101: "B.Sc Biodiversity & Conservation",
    3102: "B.Sc Coastal Management",

    # Marine Science & Aquaculture (ci == 32)
    3200: "B.F.Sc (Bachelor of Fisheries Science)",
    3201: "B.Sc Marine Biology",
    3202: "B.Sc Aquaculture",
    3203: "B.Sc Oceanography",

    # Geology & Planetary Science (ci == 33)
    3300: "BS-MS Geological Sciences",
    3301: "B.Sc Geology (Hons)",
    3302: "B.Sc Geophysics",
    3303: "Diploma in Mining",

    # Ocean & Earth System Science (ci == 34)
    3400: "B.Sc Atmospheric Science",
    3401: "B.Sc Meteorology",
    3402: "B.Sc GIS & Remote Sensing",

    # Core Nutrition (ci == 35)
    3500: "B.Sc Nutrition & Dietetics",
    3501: "B.Sc Clinical Nutrition",
    3502: "B.Sc Home Science",
    3503: "Diploma in Dietetics",

    # Food Technology & Processing (ci == 36)
    3600: "B.Tech Food Technology",
    3601: "B.Sc Food Science & Quality Control",
    3602: "B.Sc Food Processing",
    3603: "Diploma in Food Tech",

    # Food Quality & Health Applied Studies (ci == 37)
    3700: "B.Sc Food Nutrition & Preservation",
    3701: "B.Sc Nutraceuticals",
    3702: "B.Voc Food Processing",

    # Core & Applied Psychology (ci == 38)
    3800: "B.Sc / B.A Psychology (Hons)",
    3801: "B.Sc Applied Psychology",
    3802: "B.A Psychology",
    3803: "Diploma in Counselling",

    # Advanced Cognitive Sciences (ci == 39)
    3900: "B.Sc Cognitive Science",
    3901: "B.Sc Neuroscience",
    3902: "B.Sc Behavioural Science",
    3903: "Diploma in Child Psychology",

    # Human Development & Research (ci == 40)
    4000: "B.Sc Human Development",
    4001: "B.Sc Anthropology",
    4002: "B.A Sociology",
    4003: "Diploma in Social Work",

    # Behavioural & Crime Studies (ci == 41)
    4100: "B.Sc Criminology & Forensic Science",
    4101: "B.A Criminology",
    4102: "Diploma in Criminal Justice",

    # Core Forensic Science (ci == 42)
    4200: "B.Sc Forensic Science (Hons)",
    4201: "B.Sc Forensic Chemistry",
    4202: "B.Sc Cyber Forensic",
    4203: "B.Sc Forensic Biotechnology",
    4204: "Diploma in Forensic Investigation",

    # Behavioural & Crime Studies (Forensic) (ci == 43)
    4300: "B.A / B.Sc Criminology",
    4301: "B.Sc Forensic Psychology",
    4302: "Diploma in Criminology",
    4303: "Certificate in Crime Scene Management",

    # Core Chemical & Biochemical Sciences (ci == 44)
    4400: "BS-MS Chemical Sciences",
    4401: "B.Sc (Hons) Chemistry",
    4402: "B.Sc Biochemistry",
    4403: "B.Sc Applied Chemistry",
    4404: "Diploma in Chemical Tech",
    4405: "Certificate in Lab Assistant",

    # Applied Chemical Sciences (ci == 45)
    4500: "B.Sc Industrial Chemistry",
    4501: "B.Sc Polymer Science",
    4502: "B.Sc Textile Chemistry",
    4503: "Diploma in Petrochemical Engg",
    4504: "Certificate in Plastics Tech",

    # Chemical Technology & Material Sciences (ci == 46)
    4600: "B.Sc Materials Science",
    4601: "B.Tech Plastics Technology",
    4602: "B.Sc Ceramics",
    4603: "Diploma in Ceramic Tech",
    4604: "Certificate in Material Testing",

    # Environmental & Industrial Safety (ci == 47)
    4700: "B.Sc Fire & Industrial Safety",
    4701: "B.Sc Environmental Science",
    4702: "Diploma in Industrial Safety",
    4703: "Fireman Training Course",

    # Science-Based Chemistry Programs (ci == 48)
    4800: "B.Sc (Hons) Chemistry",
    4801: "B.Sc Physical Science (with Chem)",
    4802: "B.Sc General Science",
    4803: "Diploma in Chemical Engineering",
    4804: "Lab Technician Course",

    # Aviation Science (ci == 49)
    4900: "Commercial Pilot License (CPL)",
    4901: "B.Sc Aviation",
    4902: "Cabin Crew Training",

    # Design Streams (ci == 50)
    5000: "B.Des (Bachelor of Design)",
    5001: "B.F.Tech (Apparel Production)",
    5002: "B.Sc Fashion Design",
    5003: "Diploma in Design",

    # Commerce & Accounts (ci == 51)
    5100: "B.Com (Hons)",
    5101: "B.Com General",
    5102: "BBA Finance",
    5103: "Diploma in Accounting",

    # Professional Management (ci == 52)
    5200: "IPM (Integrated Programme in Management)",
    5201: "BMS / BBA",
    5202: "BBA Hospital Management",
    5203: "Diploma in Business Mgmt",

    # Economics & Commerce (ci == 53)
    5300: "B.A Economics (Hons)",
    5301: "B.A Economics",
    5302: "B.Com",

    # Business & Startups (ci == 54)
    5400: "BBA Entrepreneurship",
    5401: "BBA International Business",
    5403: "Diploma in Entrepreneurship",

    # Law & Legal Studies (ci == 55)
    5500: "B.A LL.B (Hons) - 5 Year Integrated",
    5501: "BBA LL.B",
    5502: "B.Com LL.B",
    5503: "Diploma in Cyber Law",

    # Government Civil Services & Public Administration (ci == 56)
    5600: "B.A Public Administration",
    5601: "B.A Political Science",
    5602: "Diploma in Public Admin",

    # Social Sciences (ci == 57)
    5700: "BSW (Bachelor of Social Work)",
    5701: "B.A History / Sociology",
    5702: "B.A General",

    # Liberal Arts & Human Studies (ci == 58)
    5800: "B.A Liberal Arts",
    5801: "B.A Philosophy",
    5802: "B.A Humanities",
    5803: "Diploma in Arts",

    # Military Studies (ci == 59)
    5900: "B.Sc Military Science",
    5901: "B.Sc Defence Studies",
    5902: "National Cadet Corps (NCC) 'C' Cert",

    # Hospitality & Tourism (ci == 60)
    6000: "B.Sc H&HA (Hospitality & Hotel Admin)",
    6001: "BHM (Bachelor of Hotel Mgmt)",
    6002: "B.A Travel & Tourism",
    6003: "Diploma in Front Office",

    # Media & Communication (ci == 61)
    6100: "BMM / B.A Journalism & Mass Comm",
    6101: "B.Sc Multimedia & Animation",
    6102: "B.A Film Studies",
    6103: "Diploma in Journalism",

    # Arts & Humanities (ci == 62)
    6200: "BFA (Bachelor of Fine Arts)",
    6201: "BPA (Bachelor of Performing Arts)",
    6202: "B.A English (Hons)",
    6203: "Diploma in Fine Arts",

    # Integrated Teaching Degrees (ci == 63)
    6300: "B.Sc.B.Ed (Integrated 4 years)",
    6301: "B.A.B.Ed (Integrated)",
    6302: "B.El.Ed (Elementary Education)",
    6303: "D.El.Ed (Diploma)",

    # Early Childhood Teaching (ci == 64)
    6400: "B.Ed (Early Childhood)",
    6401: "Diploma in ECCE (Early Childhood Care)",

    # Teaching / Research (ci == 65)
    6500: "BS-MS Biological Sciences (Research)",
    6501: "BS-MS Physical Sciences",
    6502: "BS-MS Chemical Sciences",
    6503: "B.Sc General",

    # Cognitive & Behavioural Science (ci == 66)
    6600: "BS Cognitive Science",
    6601: "B.Sc Psychology",
    6602: "B.A Psychology",

    # Environmental & Nanotechnology (ci == 67)
    6700: "B.Tech Biotechnology (Nanotech Elective)",
    6701: "B.Sc Nanoscience",
    6702: "Diploma in Nanotech",

    # Sports Management & Sports Science (ci == 68)
    6800: "B.Sc Sports Science",
    6801: "BBP (Bachelor of Physical Education)",
    6802: "BSM (Bachelor of Sports Management)",
    6803: "Diploma in Sports Coaching",

    # Tech & IT Fields (ci == 69)
    6900: "BCA (Bachelor of Computer Applications)",
    6901: "B.Sc IT (Information Technology)",
    6902: "B.Sc Data Science (Bio-Informatics focus)",
    6903: "B.Sc Computer Science",
    6904: "B.Des (Interaction Design)",
    6905: "Certificate in Web Design",
}

PCB_EXAM_MAP = {
    # Medical & Allied Health (ci == 1)
    150: "NEET (UG)",
    151: "NEET (UG)",
    152: "NEET (UG) / State AYUSH Counselling",
    153: "NEET (UG) / State AYUSH Counselling",
    154: "NEET (UG) / State AYUSH Counselling",
    155: "NEET (UG) / State AYUSH Counselling",
    156: "NEET (UG)",

    # Nursing & Health Management (ci == 2)
    250: "NEET / AIIMS Nursing Entrance / JIPMER / MH-Nursing-CET",
    251: "CUET-UG / AIIMS Paramedical / State Paramedical Board",
    252: "State Paramedical CET / CUET",
    253: "CUET / Merit-Based",
    254: "Merit-Based / University Entrance",

    # Diagnostic & Lab Sciences (ci == 3)
    350: "CUET / AIIMS Paramedical / KCET / State Paramedical",
    351: "AIIMS Paramedical / JIPMER / CUET / NEET (some institutes)",
    352: "CUET / State Paramedical Exams",
    353: "JIPMER / All India Paramedical",
    354: "State Paramedical Board / Merit",

    # Vision & Operation Support (ci == 4)
    450: "AIIMS Paramedical / CUET / NEET (some colleges)",
    451: "State Paramedical CET / JIPMER",
    452: "AIIMS Paramedical / CUET / State CETs",
    453: "State Paramedical Board",

    # Clinical & Specialized Tech (ci == 5)
    550: "JIPMER / AIIMS Paramedical / KCET / NEET",
    551: "State Paramedical / CUET / JIPMER",
    552: "CUET / State Allied Health Entrance",
    553: "KCET / State Paramedical / Merit",

    # Physical & Occupational Therapy Sciences (ci == 6)
    650: "NEET (Often mandatory for Govt) / IPU CET / State CETs",
    651: "NEET / IPU CET / CMC Vellore Entrance",
    652: "CUET / NCERT RIE",
    653: "State Paramedical Board",

    # Speech & Audiology (ci == 7)
    750: "NEET / AIISH Entrance Exam / CUET",
    751: "AIISH Entrance / CUET / State CETs",
    752: "RCI Recognized Exams / CUET",
    753: "RCI Recognized Institutes / Merit",

    # Pharmacy (ci == 8)
    850: "State CETs (KCET, MHT-CET, WBJEE) / CUET / BITSAT",
    851: "KCET / MHT-CET / State CETs / GPAT (PG only, avoid for UG)",
    852: "State Polytechnic / Pharmacy Council Admission / Merit",
    853: "CUET / Merit-Based",

    # Chemical Technology Courses (ci == 9)
    950: "CUET / State University Entrance",
    951: "CUET / Merit-Based",
    952: "University Entrance / Merit",
    953: "CUET / Merit",
    954: "CUET / Merit",

    # Core & Applied Biotechnology (ci == 10)
    1050: "CUET / IAT (IISER) / NEST / KCET (Agri-Biotech)",
    1051: "CUET / State University Entrance",
    1052: "CUET / Merit",
    1053: "CUET / DU ET",
    1054: "CUET / Merit",

    # Advanced & Computational Biology (ci == 11)
    1150: "CUET / State CETs",
    1151: "CUET / IAT (IISER)",
    1152: "CUET / Merit",

    # Tech & Research-Based Biology (ci == 12)
    1250: "JEE Main / KCET / WBJEE / VITEEE (Private)",
    1251: "IAT (IISER Aptitude Test) / NEST",
    1252: "CUET / DU Entrance",
    1253: "IAT (IISER) / CUET",

    # Botany (Expanded) (ci == 13)
    1350: "CUET / OUAT / BHU UET",
    1351: "CUET / Merit",
    1352: "CUET / Merit",
    1353: "CUET / Merit",

    # Applied Plant Biology (ci == 14)
    1450: "CUET (ICAR-UG) / KCET",
    1451: "CUET / Merit",
    1452: "CUET / State Agri CETs",
    1453: "Merit / University Exams",

    # Agriculture-Oriented Botany (ci == 15)
    1550: "CUET (ICAR-UG) / KCET / AP EAMCET / MHT-CET",
    1551: "CUET (ICAR-UG) / HORTICET / State Agri Exams",
    1552: "State Agri CETs / CUET",
    1553: "Merit-Based",

    # Core Zoology (ci == 16)
    1650: "CUET / BHU UET / DU ET",
    1651: "CUET",
    1652: "CUET / Merit",
    1653: "CUET / Merit",

    # Specialized Animal Studies (ci == 17)
    1750: "CUET / NCBS Entrance (Research)",
    1751: "CUET",
    1752: "CUET / Merit",
    1753: "Merit-Based",

    # Applied & Veterinary-Linked Zoology (ci == 18)
    1850: "NEET (VCI Quota) / State Veterinary CETs (KCET, etc)",
    1851: "CUET / State Agri CETs",
    1852: "CUET (ICAR-UG) / State Fisheries CETs",
    1853: "State Veterinary University Entrance",

    # Animal Studies (Applied Biology) (ci == 19)
    1950: "CUET (ICAR-UG) / State Agri Exams",
    1951: "CUET (ICAR-UG) / State CETs (Requires Math sometimes, check eligibility)",
    1952: "State Veterinary University Entrance",
    1953: "Merit-Based",

    # Advanced Veterinary Fields (ci == 20)
    2050: "NEET / AIPVT",
    2051: "University Specific Entrance / CUET",
    2052: "Merit / State CET",

    # Core Veterinary Degrees (ci == 21)
    2150: "NEET (Mandatory for VCI)",
    2151: "State Veterinary University Exams",
    2152: "State Paramedical Board",
    2153: "Merit",

    # Core Agriculture Degrees (ci == 22)
    2250: "CUET (ICAR-UG) / KCET / MHT-CET / EAMCET",
    2251: "CUET (ICAR-UG) / HORTICET",
    2252: "CUET (ICAR-UG) / State Agri CETs",
    2253: "CUET (ICAR-UG) / Merit",

    # Agri-Tech & Engineering (ci == 23)
    2350: "CUET (ICAR-UG) / State CETs / JEE Main (Sometimes)",
    2351: "CUET (ICAR-UG) / KCET / MHT-CET",
    2352: "Merit / CUET",

    # Agricultural Business & Rural Development (ci == 24)
    2450: "CUET / State Agri CETs",
    2451: "KCET / State Agri Exams",
    2452: "CUET / Merit",
    2453: "State Agri University Entrance",

    # Core Forestry (ci == 25)
    2550: "CUET (ICAR-UG) / State Forestry Entrance / KCET",
    2551: "State Forestry Entrance",
    2552: "University Entrance",
    2553: "Merit-Based",

    # Applied & Conservation Forestry (ci == 26)
    2650: "State Forestry Entrance",
    2651: "CUET / Merit",
    2652: "Merit / University Entrance",
    2653: "State Forest Dept Exams",

    # Technical Forestry (ci == 27)
    2750: "ICAR / State Forestry Entrance",
    2751: "CUET",
    2752: "State Tech Board",

    # Core Environmental Studies (ci == 28)
    2850: "CUET / BHU UET / CUCET",
    2851: "CUET",
    2852: "Merit",

    # Earth & Geosciences (ci == 29)
    2950: "CUET / BHU UET / PU CET",
    2951: "CUET / IAT (IISER)",
    2952: "CUET / Merit",

    # Environmental Engineering & Tech (ci == 30)
    3050: "JEE Main / State CETs (KCET/MHT-CET)",
    3051: "CUET / Merit",
    3052: "State Polytechnic CET",

    # Applied & Research Environmental Degrees (ci == 31)
    3150: "IAT (IISER) / NEST",
    3151: "CUET",
    3152: "Merit-Based",

    # Marine Science & Aquaculture (ci == 32)
    3250: "CUET (ICAR-UG) / State Fisheries CETs",
    3251: "CUSAT CAT / CUET / University Entrance",
    3252: "State Agri/Fisheries CETs",
    3253: "CUSAT CAT / CUET",

    # Geology & Planetary Science (ci == 33)
    3350: "IAT (IISER) / IIT JAM (For MSc, keeping for future ref)",
    3351: "CUET / BHU UET",
    3352: "CUET / BHU UET",
    3353: "State Polytechnic",

    # Ocean & Earth System Science (ci == 34)
    3450: "CUET / CUSAT CAT",
    3451: "CUET",
    3452: "University Entrance / Merit",

    # Core Nutrition (ci == 35)
    3550: "CUET / State CETs (Home Science)",
    3551: "CUET / AIIMS Paramedical",
    3552: "CUET (ICAR-UG for Agri-HomeSci) / State CETs",
    3553: "Merit / State Board",

    # Food Technology & Processing (ci == 36)
    3650: "CUET (ICAR-UG) / KCET / MHT-CET / WBJEE",
    3651: "CUET / University Entrance",
    3652: "CUET / State Vocational CET",
    3653: "State Polytechnic CET",

    # Food Quality & Health Applied Studies (ci == 37)
    3750: "CUET",
    3751: "University Specific Entrance",
    3752: "CUET / Merit",

    # Core & Applied Psychology (ci == 38)
    3850: "CUET (Psychology Domain) / BHU UET / MET",
    3851: "CUET / IPU CET",
    3852: "CUET / Merit",
    3853: "Merit-Based",

    # Advanced Cognitive Sciences (ci == 39)
    3950: "IIT Kanpur (CogJET - check UG eligibility) / IISER IAT",
    3951: "Overseas Exams / Specific Private Univs",
    3952: "CUET / NFSU (Forensic Psych)",
    3953: "Merit",

    # Human Development & Research (ci == 40)
    4050: "CUET (Home Science Stream) / Merit",
    4051: "CUET / OUAT / University Entrance",
    4052: "CUET",
    4053: "Merit",

    # Behavioural & Crime Studies (ci == 41)
    4150: "CUET / NFAT (NFSU) / KCET",
    4151: "CUET / University Entrance",
    4152: "Merit",

    # Core Forensic Science (ci == 42)
    4250: "NFAT (National Forensic Admission Test - NFSU) / CUET",
    4251: "NFAT (NFSU) / CUET",
    4252: "NFAT (NFSU) / State CETs",
    4253: "NFAT / CUET",
    4254: "Private / Merit",

    # Behavioural & Crime Studies (Forensic) (ci == 43)
    4350: "CUET / NFAT (NFSU)",
    4351: "NFAT (NFSU)",
    4352: "Merit",
    4353: "Merit",

    # Core Chemical & Biochemical Sciences (ci == 44)
    4450: "IAT (IISER) / NEST",
    4451: "CUET / BHU UET / JAM (PG)",
    4452: "CUET / State University Entrance",
    4453: "CUET",
    4454: "State Polytechnic",
    4455: "Merit",

    # Applied Chemical Sciences (ci == 45)
    4550: "CUET / State CETs",
    4551: "CUET / CIPET JEE (Central Inst of Plastics)",
    4552: "CUET / NIFT (Tech)",
    4553: "State Polytechnic",
    4554: "CIPET / Merit",

    # Chemical Technology & Material Sciences (ci == 46)
    4650: "CUET / IAT (IISER)",
    4651: "CIPET JEE / State CETs",
    4652: "State CETs / Merit",
    4653: "State Polytechnic",
    4654: "Merit",

    # Environmental & Industrial Safety (ci == 47)
    4750: "AIFSET / State Govt Entrance",
    4751: "CUET",
    4752: "State Tech Board",
    4753: "State Fire Dept",

    # Science-Based Chemistry Programs (ci == 48)
    4850: "CUET (Top Central Universities)",
    4851: "CUET / DU",
    4852: "Merit / CUET",
    4853: "State Polytechnic",
    4854: "Merit",

    # Aviation Science (ci == 49)
    4950: "IGRUA Entrance / DGCA Exams",
    4951: "Mumbai University Entrance / CUET",
    4952: "Airline Specific / Private Institutes",

    # Design Streams (ci == 50)
    5050: "NID DAT / UCEED (IIT Bombay) / NIFT (Fashion)",
    5051: "NIFT GAT (Maths sometimes needed, check)",
    5052: "AIEED / FDDI AIST / CUET",
    5053: "Merit / State Tech Board",

    # Commerce & Accounts (ci == 51)
    5150: "CUET (General Test) / IPU CET",
    5151: "CUET / Merit",
    5152: "CUET / SET / NPAT",
    5153: "Merit",

    # Professional Management (ci == 52)
    5250: "IPMAT (IIM Indore/Rohtak) / JIPMAT",
    5251: "CUET / DU JAT (Defunct, now CUET) / SET / NPAT",
    5252: "CUET / Merit",
    5253: "Merit",

    # Economics & Commerce (ci == 53)
    5350: "CUET (Maths usually required, check eligibility)",
    5351: "CUET / Merit",
    5352: "Merit",

    # Business & Startups (ci == 54)
    5450: "CUET / SET (Symbiosis) / NPAT (NMIMS)",
    5451: "CUET / Merit",
    5453: "Merit",

    # Law & Legal Studies (ci == 55)
    5550: "CLAT (National Law Univs) / AILET (NLU Delhi)",
    5551: "SLAT (Symbiosis) / LSAT-India / MH-CET Law",
    5552: "CUET (Law Domain) / State Law CETs",
    5553: "Merit",

    # Government Civil Services & Public Administration (ci == 56)
    5650: "CUET / UPSC (Prep starts here)",
    5651: "CUET / Merit",
    5652: "Merit",

    # Social Sciences (ci == 57)
    5750: "CUET / TISS-BAT (if applicable) / Merit",
    5751: "CUET",
    5752: "Merit",

    # Liberal Arts & Human Studies (ci == 58)
    5850: "CUET / Private Univ Entrance (Ashoka/Krea/FLAME)",
    5851: "CUET",
    5852: "CUET",
    5853: "Merit",

    # Military Studies (ci == 59)
    5950: "NDA (National Defence Academy - Army Wing) / CDS (Post Grad)",
    5951: "CUET / Merit",
    5952: "Join via NCC Entry Schemes",

    # Hospitality & Tourism (ci == 60)
    6050: "NCHMCT JEE (National Council for Hotel Mgmt)",
    6051: "IPU CET / CUET / MAH-HM-CET",
    6052: "CUET / Merit",
    6053: "Merit",

    # Media & Communication (ci == 61)
    6150: "CUET / IPU CET / SET (Media)",
    6151: "CUET / College Entrance",
    6152: "FTII JET (Post Grad primarily) / CUET",
    6153: "Merit",

    # Arts & Humanities (ci == 62)
    6250: "CUET (Fine Arts) / College Entrance",
    6251: "CUET / Merit",
    6252: "CUET",
    6253: "Merit",

    # Integrated Teaching Degrees (ci == 63)
    6350: "NCERT RIE CEE (Common Entrance Exam) / CUET",
    6351: "NCERT RIE CEE / State B.Ed CETs",
    6352: "CUET / DU B.El.Ed Entrance",
    6353: "State DElEd Entrance / Merit",

    # Early Childhood Teaching (ci == 64)
    6450: "State B.Ed CET (After Graduation usually)",
    6451: "IGNOU / State Merit",

    # Teaching / Research (ci == 65)
    6550: "IAT (IISER) / NEST (NISER)",
    6551: "IAT (IISER) / NEST",
    6552: "IAT (IISER) / NEST",
    6553: "CUET",

    # Cognitive & Behavioural Science (ci == 66)
    6650: "IITs (Check specific IITs for BS programs) / IISER",
    6651: "CUET",
    6652: "Merit",

    # Environmental & Nanotechnology (ci == 67)
    6750: "JEE Main / State CETs",
    6751: "CUET / University Entrance",
    6752: "Merit",

    # Sports Management & Sports Science (ci == 68)
    6850: "CUET / National Sports University Entrance (NSU)",
    6851: "CUET / State BPEd CET",
    6852: "SMAT / CUET",
    6853: "SAI (Sports Authority of India) Entrance",

    # Tech & IT Fields (ci == 69)
    6950: "CUET / IPU CET (Check Math criteria) / BCA Entrance",
    6951: "CUET / State University Entrance",
    6952: "CUET / Private Univs",
    6953: "CUET / Merit (Often requires Math)",
    6954: "UCEED / NID",
    6955: "Merit",
}

@csrf_exempt
def puc_predict_pcb(request):  # Changed function name to lowercase to match URL convention if needed

    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=400)

    try:
        data = json.loads(request.body)

        if data.get("category") != "PU" or data.get("Cycle") != "PCB":
            return JsonResponse({"error": "Only PU -> Science -> PCB supported."}, status=400)

        if PCB_MODEL_REC is None or PCB_MODEL_EXAM is None:
            return JsonResponse({"error": "PCB models not loaded"}, status=500)
        
        required_fields = ["Physics", "Chemistry", "Biology", "English", "InterestedField"]
        missing = [x for x in required_fields if x not in data]

        if missing:
            return JsonResponse({"error": f"Missing fields: {missing}"}, status=400)

        physics = int(data["Physics"])
        chemistry = int(data["Chemistry"])
        biology = int(data["Biology"]) 
        english = int(data["English"])
        interested = int(data["InterestedField"])

        df_in = pd.DataFrame([[physics, chemistry, biology, english, interested]],
            columns=["Physics", "Chemistry", "Biology", "English", "CareerInterest"]
        )

        rec_code = int(PCB_MODEL_REC.predict(df_in)[0])
        exam_code = int(PCB_MODEL_EXAM.predict(df_in)[0])

        degree_text = PCB_DEGREE_MAP.get(rec_code, "Unknown Degree")
        exam_text = PCB_EXAM_MAP.get(exam_code, "Unknown Exam")

        print("\n---- PCB DEBUG ----")
        print("Marks:")
        print(" Physics:", physics)
        print(" Chemistry:", chemistry)
        print(" Biology:", biology)
        print(" English:", english)
        print(" CareerInterest (ID):", interested)

        print("\nPredictions:")
        print(" Degree Code:", rec_code, "->", degree_text)
        print(" Exam Code:", exam_code, "->", exam_text)
        print("--------------------\n")
        
        return JsonResponse({
            "Recommended Degree": degree_text,
            "Suitable Exam": exam_text
        })

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)





#Commerce...

# ---------------- EBACs MODELS (Load at server start) ----------------

EBACS_BASE_PATH = os.path.join(BASE_DIR, "data", "datasets", "12th", "Commerce", "EBACs")

try:
    EBACS_MODEL_RECOMMEND = joblib.load(os.path.join(EBACS_BASE_PATH, "rf_recommendation_model.pkl"))
    EBACS_MODEL_EXAMS = joblib.load(os.path.join(EBACS_BASE_PATH, "rf_exams_model.pkl"))
    EBACS_LABELS = joblib.load(os.path.join(EBACS_BASE_PATH, "label_encoders.pkl"))

    print("EBACs models loaded successfully at startup.")
except Exception as e:
    print("EBACs model load error:", e)
    EBACS_MODEL_RECOMMEND = None
    EBACS_MODEL_EXAMS = None
    EBACS_LABELS = None

#EBACs
@csrf_exempt
def puc_predict_ebacs(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method."})

    try:
        # Check model availability
        if not EBACS_MODEL_RECOMMEND or not EBACS_MODEL_EXAMS or not EBACS_LABELS:
            return JsonResponse({"error": "EBACs models not loaded properly."})

        data = json.loads(request.body)

        if data.get("category") != "PU" or data.get("Cycle") != "EBACs":
            return JsonResponse({"error": "Only PU → Commerce → EBACs supported."})

        # Subjects (exact training order)
        subjects = ["Economics", "Business", "Accountancy", "ComputerScience", "English"]
        features = []

        # Handle input safely
        for sub in subjects:
            key = sub.lower().replace(" ", "")
            val = data.get(key, 33)

            try:
                val = int(val)
                val = max(33, min(100, val))
            except:
                val = 33

            features.append(val)

        # Career Interest encoding
        career_interest = data.get("CareerInterest", "")
        le_career = EBACS_LABELS["career"]
        le_recommend = EBACS_LABELS["recommendation"]
        le_exams = EBACS_LABELS["exams"]

        if career_interest in le_career.classes_:
            encoded_interest = int(le_career.transform([career_interest])[0])
        else:
            encoded_interest = 0

        features.append(encoded_interest)

        # Create DataFrame
        df = pd.DataFrame([features], columns=subjects + ["CareerInterest"])

        # Predictions
        rec_encoded = EBACS_MODEL_RECOMMEND.predict(df)[0]
        exam_encoded = EBACS_MODEL_EXAMS.predict(df)[0]

        rec_decoded = le_recommend.inverse_transform([rec_encoded])[0]
        exam_decoded = le_exams.inverse_transform([exam_encoded])[0]

        # Debug
        print("\n---------------- EBACs Debug Info ----------------")
        print("Received JSON:", data)
        print("Processed Features:", features)
        print("CareerInterest Encoded:", encoded_interest)
        print("Predicted Recommendation:", rec_decoded)
        print("Predicted Exam:", exam_decoded)
        print("------------------------------------------------\n")

        return JsonResponse({
            "recommendation": {
                "Recommended Degree": rec_decoded,
                "Suitable Exam": exam_decoded
            }
        })

    except Exception as e:
        print("EBACs Error:", e)
        return JsonResponse({"error": str(e)})




# ---------------- EBAG MODELS (Load at server start) ----------------

EBAG_BASE_PATH = os.path.join(BASE_DIR, "data", "datasets", "12th", "Commerce", "EBAG")

try:
    EBAG_MODEL_RECOMMEND = joblib.load(os.path.join(EBAG_BASE_PATH, "rf_recommendation_model.pkl"))
    EBAG_MODEL_EXAMS = joblib.load(os.path.join(EBAG_BASE_PATH, "rf_exams_model.pkl"))
    EBAG_LABELS = joblib.load(os.path.join(EBAG_BASE_PATH, "label_encoders.pkl"))

    print("EBAG models loaded successfully at startup.")
except Exception as e:
    print("EBAG model load error:", e)
    EBAG_MODEL_RECOMMEND = None
    EBAG_MODEL_EXAMS = None
    EBAG_LABELS = None

#EBAG
@csrf_exempt
def puc_predict_ebag(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method."})

    try:
        if not EBAG_MODEL_RECOMMEND or not EBAG_MODEL_EXAMS or not EBAG_LABELS:
            return JsonResponse({"error": "EBAG models not loaded properly."})

        data = json.loads(request.body)

        if data.get("category") != "PU" or data.get("Cycle") != "EBAG":
            return JsonResponse({"error": "Only PU → Commerce → EBAG supported."})

        # Extract subjects
        subjects = ["Economics", "Business", "Accountancy", "Geography", "English"]
        features = []

        for sub in subjects:
            val = data.get(sub.lower(), 33)
            try:
                val = int(val)
                val = max(33, min(100, val))
            except:
                val = 33
            features.append(val)

        # Career Interest
        career_interest = data.get("CareerInterest", "")
        le_career = EBAG_LABELS["career"]
        le_recommend = EBAG_LABELS["recommendation"]
        le_exams = EBAG_LABELS["exams"]

        if career_interest in le_career.classes_:
            encoded_interest = int(le_career.transform([career_interest])[0])
        else:
            encoded_interest = 0
        features.append(encoded_interest)

        # DataFrame
        df = pd.DataFrame([features], columns=subjects + ["CareerInterest"])

        # Predictions
        rec_pred = EBAG_MODEL_RECOMMEND.predict(df)[0]
        exam_pred = EBAG_MODEL_EXAMS.predict(df)[0]

        rec_decoded = le_recommend.inverse_transform([rec_pred])[0]
        exam_decoded = le_exams.inverse_transform([exam_pred])[0]

        # Debug
        print("\n---------------- EBAG Debug Info ----------------")
        print("Received JSON:", data)
        print("Processed Features:", features)
        print("CareerInterest Encoded:", encoded_interest)
        print("Predicted Recommendation:", rec_decoded)
        print("Predicted Exam:", exam_decoded)
        print("-------------------------------------------------\n")

        return JsonResponse({
            "recommendation": {
                "Recommended Degree": rec_decoded,
                "Suitable Exam": exam_decoded
            }
        })

    except Exception as e:
        print("EBAG Error:", e)
        return JsonResponse({"error": str(e)})



#EBAH
EBAH_BASE_PATH = os.path.join(BASE_DIR, "data", "datasets", "12th", "Commerce", "EBAH")
try:
    EBAH_MODEL_RECOMMEND = joblib.load(os.path.join(EBAH_BASE_PATH, "EBAH_Recommendation_Model.pkl"))
    EBAH_MODEL_EXAMS = joblib.load(os.path.join(EBAH_BASE_PATH, "EBAH_Exams_Model.pkl"))
    EBAH_LABELS = joblib.load(os.path.join(EBAH_BASE_PATH, "EBAH_LabelEncoders.pkl"))
    print("EBAH models loaded successfully at startup.")
except Exception as e:
    print("Error loading EBAH models:", e)
    EBAH_MODEL_RECOMMEND = None
    EBAH_MODEL_EXAMS = None
    EBAH_LABELS = None


@csrf_exempt
def puc_predict_ebah(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method."})

    try:
        if not EBAH_MODEL_RECOMMEND or not EBAH_MODEL_EXAMS or not EBAH_LABELS:
            return JsonResponse({"error": "EBAH models not loaded properly."})

        data = json.loads(request.body)

        if data.get("category") != "PU" or data.get("Cycle") != "EBAH":
            return JsonResponse({"error": "Only PU → Commerce → EBAH supported."})

        # Extract marks
        subjects = ["Economics", "Business", "Accountancy", "History", "English"]
        features = []
        for sub in subjects:
            val = data.get(sub.lower(), 33)
            try:
                val = int(val)
                val = max(33, min(100, val))
            except:
                val = 33
            features.append(val)

        # Encode CareerInterest
        career_interest = data.get("CareerInterest", "")
        le_interest = EBAH_LABELS["CareerInterest"]
        le_recommend = EBAH_LABELS["Recommendation"]
        le_exam = EBAH_LABELS["Exams"]

        if career_interest in le_interest.classes_:
            encoded_interest = int(le_interest.transform([career_interest])[0])
        else:
            encoded_interest = 0
        features.append(encoded_interest)

        # Create DataFrame
        df = pd.DataFrame([features], columns=subjects + ["CareerInterest"])

        # Predict
        rec_pred = le_recommend.inverse_transform([EBAH_MODEL_RECOMMEND.predict(df)[0]])[0]
        exam_pred = le_exam.inverse_transform([EBAH_MODEL_EXAMS.predict(df)[0]])[0]

        # Debug info
        print("\n---------------- EBAH Debug Info ----------------")
        print("Received JSON:", data)
        print("Processed Features:", features)
        print("CareerInterest Encoded:", encoded_interest)
        print("Predicted Recommendation:", rec_pred)
        print("Predicted Exam:", exam_pred)
        print("-------------------------------------------------\n")

        return JsonResponse({
            "recommendation": {
                "Recommended Degree": rec_pred,
                "Suitable Exam": exam_pred
            }
        })

    except Exception as e:
        print("  EBAH Error:", e)
        return JsonResponse({"error": str(e)})


# EBAM
EBAM_BASE_PATH = os.path.join(BASE_DIR, "data", "datasets", "12th", "Commerce", "EBAM")
try:
    EBAM_MODEL_RECOMMEND = joblib.load(os.path.join(EBAM_BASE_PATH, "ebam_rec_model.pkl"))
    EBAM_MODEL_EXAMS = joblib.load(os.path.join(EBAM_BASE_PATH, "ebam_exam_model.pkl"))
    EBAM_LABELS = joblib.load(os.path.join(EBAM_BASE_PATH, "ebam_label_encoders.pkl"))
    print("EBAM models loaded successfully at startup.")
except Exception as e:
    print("Error loading EBAM models:", e)
    EBAM_MODEL_RECOMMEND = None
    EBAM_MODEL_EXAMS = None
    EBAM_LABELS = None


@csrf_exempt
def puc_predict_ebam(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method."})

    try:
        if not EBAM_MODEL_RECOMMEND or not EBAM_MODEL_EXAMS or not EBAM_LABELS:
            return JsonResponse({"error": "EBAM models not loaded properly."})

        data = json.loads(request.body)

        if data.get("category") != "PU" or data.get("Cycle") != "EBAM":
            return JsonResponse({"error": "Only PU → Commerce → EBAM supported."})

        # Extract marks
        subjects = ["Economics", "Business", "Accountancy", "Maths", "English"]
        features = []
        for sub in subjects:
            val = data.get(sub.lower(), 33)
            try:
                val = int(val)
                val = max(33, min(100, val))
            except:
                val = 33
            features.append(val)

        # Encode CareerInterest
        career_interest = data.get("CareerInterest", "")
        le_interest = EBAM_LABELS["interest"]
        le_recommend = EBAM_LABELS["rec"]
        le_exam = EBAM_LABELS["exam"]

        if career_interest in le_interest.classes_:
            encoded_interest = int(le_interest.transform([career_interest])[0])
        else:
            encoded_interest = 0
        features.append(encoded_interest)

        # Create DataFrame
        df = pd.DataFrame([features], columns=subjects + ["CareerInterest"])

        # Predict
        rec_pred = le_recommend.inverse_transform([EBAM_MODEL_RECOMMEND.predict(df)[0]])[0]
        exam_pred = le_exam.inverse_transform([EBAM_MODEL_EXAMS.predict(df)[0]])[0]

        # Debug info
        print("\n---------------- EBAM Debug Info ----------------")
        print("Received JSON:", data)
        print("Processed Features:", features)
        print("CareerInterest Encoded:", encoded_interest)
        print("Predicted Recommendation:", rec_pred)
        print("Predicted Exam:", exam_pred)
        print("-------------------------------------------------\n")

        return JsonResponse({
            "recommendation": {
                "Recommended Degree": rec_pred,
                "Suitable Exam": exam_pred
            }
        })

    except Exception as e:
        print("  EBAM Error:", e)
        return JsonResponse({"error": str(e)})



# ---------------- EBAS MODELS (Load at server start) ----------------

EBAS_BASE_PATH = os.path.join(BASE_DIR, "data", "datasets", "12th", "Commerce", "EBAS")

try:
    EBAS_MODEL_RECOMMEND = joblib.load(os.path.join(EBAS_BASE_PATH, "EBAS_model_recommendation.pkl"))
    EBAS_MODEL_EXAMS = joblib.load(os.path.join(EBAS_BASE_PATH, "EBAS_model_exams.pkl"))
    EBAS_LABELS = joblib.load(os.path.join(EBAS_BASE_PATH, "EBAS_label_encoders.pkl"))

    print("EBAS models loaded successfully at startup.")
except Exception as e:
    print("EBAS model load error:", e)
    EBAS_MODEL_RECOMMEND = None
    EBAS_MODEL_EXAMS = None
    EBAS_LABELS = None

# EBAS
@csrf_exempt
def puc_predict_ebas(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method."})

    try:
        if not EBAS_MODEL_RECOMMEND or not EBAS_MODEL_EXAMS or not EBAS_LABELS:
            return JsonResponse({"error": "EBAS models not loaded properly."})

        data = json.loads(request.body)

        if data.get("category") != "PU" or data.get("Cycle") != "EBAS":
            return JsonResponse({"error": "Only PU → Commerce → EBAS supported."})

        # Extract marks
        subjects = ["Economics", "Business", "Accountancy", "Statistics", "English"]
        features = []

        for sub in subjects:
            val = data.get(sub.lower(), 33)
            try:
                val = int(val)
                val = max(33, min(100, val))
            except:
                val = 33
            features.append(val)

        # Career Interest
        career_interest = data.get("CareerInterest", "")
        le_interest = EBAS_LABELS["CareerInterest"]
        le_recommend = EBAS_LABELS["Recommendation"]
        le_exams = EBAS_LABELS["Exams"]

        if career_interest in le_interest.classes_:
            encoded_interest = int(le_interest.transform([career_interest])[0])
        else:
            encoded_interest = 0

        features.append(encoded_interest)

        # Predict
        df = pd.DataFrame([features], columns=subjects + ["CareerInterest"])

        rec_pred = le_recommend.inverse_transform(
            [EBAS_MODEL_RECOMMEND.predict(df)[0]]
        )[0]

        exam_pred = le_exams.inverse_transform(
            [EBAS_MODEL_EXAMS.predict(df)[0]]
        )[0]

        # Debug
        print("\n---------------- EBAS Debug Info ----------------")
        print("Received JSON:", data)
        print("Processed Features:", features)
        print("CareerInterest Encoded:", encoded_interest)
        print("Predicted Recommendation:", rec_pred)
        print("Predicted Exam:", exam_pred)
        print("-------------------------------------------------\n")

        return JsonResponse({
            "recommendation": {
                "Recommended Degree": rec_pred,
                "Suitable Exam": exam_pred
            }
        })

    except Exception as e:
        print("  EBAS Error:", e)
        return JsonResponse({"error": str(e)})


#Degree...
def degree_page(request):
    return render(request, "data/degree.html")

















# ================================
# DEGREE MODEL LOADING
# ================================

# where to save uploaded resumes
RESUME_DIR = os.path.join(BASE_DIR, "media", "Resumes")
os.makedirs(RESUME_DIR, exist_ok=True)


def career_form(request):
    # Render the HTML template placed at templates/data/career.html
    return render(request, "data/career.html")


@csrf_exempt
def degree_predict(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method. Use POST."}, status=400)
    if DEGREE_MODEL is None:
        return JsonResponse({"error": "Degree model not loaded."}, status=500)

    try:
        # handle multipart/form-data (with file) or JSON
        saved_resume_path = ""
        if request.content_type.startswith("multipart/form-data"):
            data = request.POST.dict()
            resume_file = request.FILES.get("resume")
            if resume_file:
                ext = os.path.splitext(resume_file.name)[1]
                fname = f"{get_random_string(12)}{ext}"
                saved_path = os.path.join(RESUME_DIR, fname)
                with open(saved_path, "wb+") as dest:
                    for chunk in resume_file.chunks():
                        dest.write(chunk)
                saved_resume_path = saved_path
        else:
            try:
                data = json.loads(request.body)
            except:
                data = {}

        # Map frontend fields to model features
        Percentage_12th = data.get("Percentage_12th", "")
        Stream_12th = data.get("Stream_12th") or data.get("degreeType", "")
        Interest_Area = data.get("Interest_Area") or data.get("interestArea") or ""
        Skills = data.get("Skills") or data.get("skills") or ""
        Course_Chosen_After12th = data.get("Course_Chosen_After12th") or data.get("courseAfter12", "")
        Career_Goal = data.get("Career_Goal") or data.get("careerGoal") or ""
        Government_Exams_List = data.get("Government_Exams_List", "")
        Masters_Completed = data.get("Masters_Completed", "No")
        Masters_Course = data.get("Masters_Course", "")
        UG_CGPA = data.get("UG_CGPA") or data.get("ugcgpa") or ""
        PG_CGPA = data.get("PG_CGPA") or data.get("pgcgpa") or ""

        df = pd.DataFrame([{
            "Percentage_12th": Percentage_12th,
            "Stream_12th": Stream_12th,
            "Interest_Area": Interest_Area,
            "Skills": Skills,
            "Course_Chosen_After12th": Course_Chosen_After12th,
            "Career_Goal": Career_Goal,
            "Government_Exams_List": Government_Exams_List,
            "Masters_Completed": Masters_Completed,
            "Masters_Course": Masters_Course,
            "UG_CGPA": UG_CGPA,
            "PG_CGPA": PG_CGPA
        }])

        pred = DEGREE_MODEL.predict(df)[0]

        if isinstance(pred, str) and " | " in pred:
            career, higher = pred.split(" | ", 1)
        else:
            career = str(pred)
            higher = "Not Applicable"

        combined = f"Recommended Career: {career} | Recommended Higher Studies: {higher}"

        return JsonResponse({
            "recommended_career": career,
            "recommended_higher_studies": higher,
            "recommendation": combined,
            "resume_saved": bool(saved_resume_path),
            "resume_path": saved_resume_path
        })

    except Exception as e:
        traceback.print_exc()
        return JsonResponse({"error": str(e)}, status=500)


@csrf_exempt
def unemployed_predict(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method. Use POST."}, status=400)

    try:
        # Accept form-data or JSON
        if request.content_type.startswith("multipart/form-data"):
            data = request.POST.dict()
        else:
            try:
                data = json.loads(request.body)
            except:
                data = {}

        skills_raw = (data.get("skillsUnemp") or data.get("skills") or "") or ""
        skills = [s.strip().lower() for s in skills_raw.split(",") if s.strip()]
        desired = (data.get("desiredRolesUnemp") or data.get("desiredRoles") or "").strip()
        experience = 0
        try:
            experience = int(data.get("experienceYearsUnemp") or data.get("experienceYears") or 0)
        except:
            experience = 0
        willing_to_train = (data.get("willingToTrain") or "").strip().lower()

        suggestions = []
        next_steps = []

        if any(k in skills for k in ("python", "excel", "sql", "data")):
            suggestions.append("Entry-level data / analyst / automation roles or internships.")
            next_steps.append("Build 1-2 small projects, upload to GitHub, and learn basic SQL and data viz.")
        elif any(k in skills for k in ("sales","communication","marketing")):
            suggestions.append("Customer support / Sales / Business Development roles.")
            next_steps.append("Prepare a short achievement-based CV and practice role-specific interviews.")
        else:
            suggestions.append("Internships, apprenticeships, or short training-driven roles.")
            next_steps.append("Take short bootcamps (4–12 weeks) and apply simultaneously.")

        if experience >= 3:
            next_steps.append("Target mid-level or specialist trainee roles and highlight measurable outcomes.")
        if willing_to_train == "yes":
            next_steps.append("Enroll in a short targeted course and start portfolio projects.")

        if desired:
            suggestions.insert(0, f"Focus on roles like: {desired}")

        suggestion_text = " | ".join(suggestions)

        return JsonResponse({
            "suggestion": suggestion_text,
            "next_steps": next_steps,
            "recommendation": suggestion_text
        })

    except Exception as e:
        traceback.print_exc()
        return JsonResponse({"error": str(e)}, status=500)


@csrf_exempt
def resume_predict(request):
    # alias to unemployed_predict for backward compatibility
    return unemployed_predict(request)





# ---------- CONFIGURE MODEL PATHS ----------
# Adjust this path to where your joblib files live if needed
DEGREE_MODEL_PATH = os.path.join(BASE_DIR, "data", "data", "models", "career_recommender_combined.joblib")

# Default pipeline model path (you can set to same as DEGREE_MODEL_PATH or another pipeline file)
MODEL_PATH = DEGREE_MODEL_PATH

# Try a fallback using settings.BASE_DIR (if the above absolute path is not present)
if not os.path.exists(MODEL_PATH):
    base_dir = getattr(settings, "BASE_DIR", None)
    if base_dir:
        base_dir_str = str(base_dir)
        # look one level up from BASE_DIR (similar to your original attempt)
        alt = os.path.join(os.path.dirname(os.path.dirname(base_dir_str)), "career_recommender_combined.joblib")
        if os.path.exists(alt):
            MODEL_PATH = alt

# ---------- LOAD MODELS (but don't crash the app on import) ----------
pipe = None
DEGREE_MODEL = None

print("Looking for Degree model at:", DEGREE_MODEL_PATH)
try:
    if os.path.exists(DEGREE_MODEL_PATH):
        DEGREE_MODEL = joblib.load(DEGREE_MODEL_PATH)
        print(" Degree Model Loaded Successfully!")
    else:
        DEGREE_MODEL = None
        logger.warning("Degree model not found at: %s", DEGREE_MODEL_PATH)
        print(" Degree model NOT FOUND at:", DEGREE_MODEL_PATH)
except Exception as e:
    DEGREE_MODEL = None
    logger.exception("Failed to load degree model from %s", DEGREE_MODEL_PATH)
    print(" Error loading Degree Model:", e)

try:
    if MODEL_PATH and os.path.exists(MODEL_PATH):
        pipe = joblib.load(MODEL_PATH)
        logger.info("Pipeline model loaded successfully from %s", MODEL_PATH)
    else:
        logger.warning("Pipeline model not found at: %s", MODEL_PATH)
except Exception as e:
    logger.exception("Failed to load pipeline model from %s", MODEL_PATH)
    pipe = None

# ---------- EXPECTED FIELDS (must match training) ----------
EXPECTED_FIELDS = [
    "Percentage_12th",
    "Stream_12th",
    "Interest_Area",
    "Skills",
    "Course_Chosen_After12th",
    "Career_Goal",
    "Government_Exams_List",
    "Masters_Completed",
    "Masters_Course",
    "UG_CGPA",
    "PG_CGPA",
]

def _coerce_input(payload: dict):
    """
    Build a one-row DataFrame matching EXPECTED_FIELDS and coerce numeric fields.
    """
    row = {}
    for f in EXPECTED_FIELDS:
        v = payload.get(f) if payload is not None else None

        if f in ("Percentage_12th", "UG_CGPA", "PG_CGPA"):
            if v is None or (isinstance(v, str) and v.strip() == ""):
                row[f] = None
            else:
                try:
                    row[f] = float(v)
                except Exception:
                    row[f] = None
        else:
            row[f] = "" if v is None else str(v)

    df = pd.DataFrame([row], columns=EXPECTED_FIELDS)
    return df

# ---------- API VIEW ----------
@csrf_exempt
@require_POST
def recommendation_api(request):
    """
    POST /api/recommendation/
    Body: JSON { "category": "Degree", "payload": { ... } }
    """
    # If pipe not loaded, return JSON error (prevents HTML error pages)
    if pipe is None:
        return JsonResponse({"error": "Model pipeline not loaded on server. Check server logs."}, status=500)

    try:
        payload_json = json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return HttpResponseBadRequest(json.dumps({"error": "Invalid JSON body"}), content_type="application/json")

    category = payload_json.get("category")
    payload = payload_json.get("payload") or {}

    # Build input DataFrame
    try:
        X_input = _coerce_input(payload)
    except Exception as e:
        return JsonResponse({"error": f"Failed to prepare input: {str(e)}"}, status=400)

    # Predict
    try:
        preds = pipe.predict(X_input)
    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        return JsonResponse({"error": f"Model prediction failed: {str(e)}"}, status=500)

    combined = preds[0] if len(preds) else ""
    recommended_career = combined
    recommended_higher = None

    if isinstance(combined, str) and " | " in combined:
        try:
            recommended_career, recommended_higher = [s.strip() for s in combined.split(" | ", 1)]
        except Exception:
            recommended_career = combined
            recommended_higher = None

    result = {
        "combined_target": combined,
        "recommended_career": recommended_career,
        "recommended_higher_studies": recommended_higher,
        "raw_prediction": combined,
    }
    return JsonResponse(result, status=200)
