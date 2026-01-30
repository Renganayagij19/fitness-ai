# ai_api/serializers.py
from rest_framework import serializers
from django.contrib.auth import get_user_model
from .models import UserProfile, InbodyReport

User = get_user_model()

class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ("id", "username", "email")

class UserProfileSerializer(serializers.ModelSerializer):
    user = UserSerializer(read_only=True)
    class Meta:
        model = UserProfile
        fields = "__all__"

class InbodyReportSerializer(serializers.ModelSerializer):
    class Meta:
        model = InbodyReport
        fields = "__all__"
