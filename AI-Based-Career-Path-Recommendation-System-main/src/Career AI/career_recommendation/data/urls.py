from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),            # Home page
    path('signup/', views.signup, name='signup'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('landing/', views.landing, name='landing'),
    path("after_landing/", views.after_landing, name="after_landing"),
    path("10th/", views.tenth, name="10th"),
    path("12th/", views.twelfth, name="12th"),
    path("career/", views.career_form, name="career"),
    path('about/', views.about, name='about'),
    path("predict/", views.predict, name="predict"),
    
    #PUC...
    path("puc_predict/", views.puc_predict, name="puc_predict"),
    path('puc_predict_pcmc/', views.puc_predict_pcmc, name='puc_predict_pcmc'),
    path("puc_predict_pcm/", views.puc_predict_pcm, name="puc_predict_pcm"),
    path("puc_predict_pcb/", views.puc_predict_pcb, name="puc_predict_pcb"),


    #Commerce...
    path("puc_predict_ebacs/", views.puc_predict_ebacs, name="puc_predict_ebacs"),
    path('puc_predict_ebag/', views.puc_predict_ebag, name='puc_predict_ebag'),
    path('puc_predict_ebah/', views.puc_predict_ebah, name='puc_predict_ebah'),
    path('puc_predict_ebam/', views.puc_predict_ebam, name='puc_predict_ebam'),
    path('puc_predict_ebas/', views.puc_predict_ebas, name='puc_predict_ebas'),

    # Degree...
    path("degree/", views.degree_page, name="degree"),
    path('degree_predict/', views.degree_predict, name='degree_predict'),
    path('unemployed_predict/', views.unemployed_predict, name='unemployed_predict'),
    path('resume_predict/', views.resume_predict, name='resume_predict'),

    # API
    path('api/recommendation/', views.recommendation_api, name='api_recommendation'),
]
