from django.urls import path
from . import views

urlpatterns = [
    # Auth
    path("auth/register/", views.register_user),
    path("auth/login/", views.login_user),

    path("profile/save/", views.save_profile),
    path("profile/get/", views.get_profile),

    path("predict/", views.predict_api, name="predict_api"),

    path("upload_inbody/", views.upload_inbody),
    path("get_inbody/", views.get_inbody),

    path("shap/", views.shap_global),
    path("shap/local/", views.shap_local),

    # InBody OCR
    path("inbody/upload/", views.upload_inbody),
    path("inbody/latest/<int:user_id>/", views.get_latest_inbody),
    path("predict/supplements/", views.predict_supplements, name="predict_supplements"),

        

]