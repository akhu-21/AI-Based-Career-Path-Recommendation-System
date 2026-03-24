# AI-Driven Career Path Recommendation System

## Project Overview
This project delivers a **full-stack, data-driven career recommendation system** targeted at high school and early college students. The application collects user-provided information such as:

- Academic records (10th and 12th grade stream)
- Personal interests and hobbies
- Self-assessed skill levels
- Optional resume uploads

A backend pipeline preprocesses the input and feeds it into a trained machine learning model to generate a ranked list of feasible career paths. The web interface, developed using Django, allows users to register, log in, submit their profiles, and view personalized suggestions along with descriptions of each career.

The system is designed to be extensible so that new algorithms, datasets, or user features can be added with minimal changes.

## Problem Statement
Choosing a career path is a complex decision influenced by a combination of personal interests, academic strengths, and market demand. Many students end up selecting fields that do not match their aptitude or fall prey to limited awareness of available options.

Key challenges addressed by the project:

- Lack of personalized guidance for students in secondary and tertiary education.
- Difficulty in mapping skills and academic achievements to suitable careers.
- Minimal use of predictive analytics in existing counseling tools.

By leveraging historical data and machine learning, the system provides dynamic recommendations that adapt to user responses, aiming to reduce dropouts, re-skilling costs, and career dissatisfaction.
## Key Features
The application offers a robust feature set for both end users and administrators:

- **User registration and role-based authentication** (students, counselors).
- **Dynamic profile form** that adapts based on selected grade and stream.
- **Real-time career suggestions** displayed with confidence scores and detailed descriptions.
- **Pre-built categorical datasets** segmented by 10th and 12th-grade specializations (PCM, PCB, Commerce, etc.).
- **Resume upload and storage** functionality for further analysis and counseling.
- **Admin panel** to upload new datasets, retrain models, and monitor usage statistics.
- **Responsive UI** using Bootstrap-compatible Django templates for desktop and mobile.

These features ensure a seamless user experience while also providing tools for ongoing model maintenance.

## Tech Stack
The project leverages modern, widely-adopted technologies for rapid development and easy deployment:

- **Programming Language:** Python 3.11+
- **Web Framework:** Django 4.x for MVC architecture and built-in admin features.
- **Machine Learning:** scikit-learn for model training, joblib for serialization.
- **Data Manipulation:** Pandas and NumPy for preprocessing and feature engineering.
- **Database:** SQLite for development; easily swappable with PostgreSQL or MySQL for production.
- **Frontend:** Django template engine supplemented with Bootstrap 5 for responsiveness.
- **Version Control:** Git and GitHub for collaboration and CI/CD pipelines.

Additional tooling may include Jupyter notebooks for exploratory data analysis and Docker for containerized deployments.

## Dataset Description
The underlying dataset is a collection of historic user profiles coupled with matched career outcomes. It includes:

- **Academic attributes:** marks/grades in relevant subjects, stream (PCM, PCB, Commerce, Arts).
- **Skills and interests:** categorical labels (e.g., programming, creative writing, analytical thinking).
- **Demographics:** optional fields for age, location, and education board.
- **Career outcome:** the career path chosen or recommended by experts.

Data is organized into separate CSV files under `data/datasets/` for 10th and 12th-grade respondents. The Django application imports these files into the `db.sqlite3` database during initial setup. The machine learning pipeline uses this aggregated data to learn mapping functions from profile features to career labels.

## Data Preprocessing
Prior to training, the raw data undergoes several preprocessing steps:

1. **Data Cleaning:** Remove or impute missing values using mean, median, or a special category (e.g., 'Unknown').
2. **Outlier Detection:** Numerical feature distributions are analyzed to cap or remove extreme values.
3. **Feature Encoding:**
   - One-hot encoding for nominal categorical variables (e.g., stream, interest).
   - Label encoding for ordinal attributes.
4. **Feature Engineering:** Create combined features such as "average STEM score" or "interest match index".
5. **Scaling:** Apply standardization or min-max scaling to numeric features for algorithms sensitive to feature magnitude.
6. **Train/Test Split:** Stratified sampling to maintain class distribution across folds.

These steps are encapsulated in a scikit-learn `Pipeline` object so that identical transformations are applied during both training and inference within the Django view.

## Model Building
The objective is to predict a category label representing a recommended career path. Multiple classification algorithms were experimented with to identify the best performer:

- **Logistic Regression:** serves as a simple, interpretable baseline.
- **Random Forest:** handles nonlinear relationships and provides feature importance.
- **Support Vector Machines (SVM):** effective for high-dimensional feature spaces.
- **Gradient Boosting (e.g., XGBoost or LightGBM):** often the top performer in structured data tasks.

Model training was carried out using `scikit-learn` with hyperparameter tuning through grid search and cross-validation (`GridSearchCV`). The best estimator, along with its preprocessing pipeline, is saved to disk as `career_recommender_combined.joblib` and loaded by the Django application at runtime to perform inference.

## Model Evaluation
Evaluation focused on both overall performance and per-class behavior:

- **Metrics:** accuracy, precision, recall, F1-score, and ROC-AUC where applicable.
- **Confusion Matrix:** visualized to assess misclassification patterns between career categories.
- **Cross-Validation:** 5-fold stratified CV to prevent overfitting and estimate generalization error.
- **Learning Curves:** plotted to verify whether more data could improve results.
- **Feature Importance:** extracted from tree-based models to understand which inputs most influenced predictions.

The final model achieved an accuracy of *X%* on the held-out test set (replace *X* with actual figure). Documentation of results and visualization scripts reside in the `notebooks/` directory for reproducibility.

## System Architecture
The application follows a modular three-tier architecture:

1. **Presentation Layer (Frontend)**
   - Django templates render forms and results pages.
   - Bootstrap 5 ensures responsive design across devices.
   - JavaScript provides basic client-side validation.

2. **Application Layer (Backend)**
   - Django views handle form submission, validation, and session management.
   - Business logic includes invoking the ML pipeline and logging user activity.
   - URL routing defined in `data/urls.py` and project-level `urls.py`.

3. **Data Layer (Model & Persistence)**
   - Preprocessing and prediction performed by a scikit-learn `Pipeline` loaded from `career_recommender_combined.joblib`.
   - SQLite database (via Django ORM) stores user profiles, resumes, and prediction history.
   - Admin interface enables data uploading and model retraining triggers.

**Operational Flow:**

```
User ➜ [Frontend Form] ➜ [Django View] ➜ [Preprocessing Pipeline] ➜ [ML Model] ➜ [Prediction] ➜ [Result Page]
```

This separation of concerns allows independent development of UI, ML, and database components.

## Installation & How to Run
Follow these steps to set up the project locally for development or evaluation:

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai-career-recommendation.git
   cd ai-career-recommendation/career_recommendation
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # source venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   The `requirements.txt` file should include packages such as Django, scikit-learn, pandas, numpy, joblib, and any others used by your project.

4. **Database migrations**
   ```bash
   python manage.py makemigrations
   python manage.py migrate
   ```

5. **Load initial dataset (optional)**
   ```bash
   python manage.py loaddata initial_data.json
   ```
   Replace with actual fixtures or use the admin panel to import CSV datasets.

6. **Run the development server**
   ```bash
   python manage.py runserver
   ```
   Open a browser and navigate to `http://127.0.0.1:8000` to access the app.

7. **Admin access**
   Create a superuser with `python manage.py createsuperuser` to manage datasets and view logs.

> **Note:** For production deployment, configure a proper database (PostgreSQL/MySQL), set up static file serving, and consider using Docker or a cloud platform.

## Future Improvements
Several enhancements can be made to increase the system's value and scalability:

- **Natural Language Processing:** Parse uploaded resumes or free-text responses to automatically extract skills and experience.
- **Expanded Dataset:** Include more diverse demographic features, industry trends, and regional job market data.
- **Feedback Loop:** Allow users to rate recommendations and incorporate collaborative filtering or reinforcement learning to adapt over time.
- **Visualization Dashboard:** Create an analytics dashboard for administrators to monitor usage patterns and model performance.
- **Microservices Architecture:** Break the ML prediction service out into a standalone API for easier scaling and reuse.
- **Deployment & CI/CD:** Containerize the application with Docker, set up continuous integration and deployment pipelines, and deploy to AWS/GCP/Azure.
- **Security Hardening:** Add input sanitization, HTTPS enforcement, and OAuth-based third-party logins.

These ideas represent a roadmap for taking the project from a campus proof-of-concept to a production-grade platform.

---
*This README provides a professional overview suitable for showcasing the project on a Data Scientist or ML Engineer resume.*
