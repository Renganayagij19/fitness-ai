from django.db import models
from django.contrib.auth.models import AbstractUser

class AppUser(AbstractUser):
    email = models.EmailField(unique=True)

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS = ["username"]

    def __str__(self):
        return self.email


class UserProfile(models.Model):
    user = models.OneToOneField(AppUser, on_delete=models.CASCADE)
    age = models.IntegerField(null=True, blank=True)
    gender = models.CharField(max_length=20, null=True, blank=True)
    height = models.FloatField(null=True, blank=True)
    weight = models.FloatField(null=True, blank=True)
    activity_level = models.CharField(max_length=50, null=True, blank=True)
    workouts_per_week = models.IntegerField(null=True, blank=True)
    goal = models.CharField(max_length=100, null=True, blank=True)
    supplements_used = models.JSONField(default=list, blank=True)

    def __str__(self):
        return f"Profile of {self.user.email}"


class InbodyReport(models.Model):
    user = models.ForeignKey(AppUser, on_delete=models.CASCADE)
    raw_json = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    # Original OCR text
    raw_text = models.TextField()

    # Parsed JSON (optional)
    raw_json = models.JSONField(null=True, blank=True)

    # Extracted Key Metrics
    weight = models.FloatField(null=True, blank=True)
    smm = models.FloatField(null=True, blank=True)
    pbf = models.FloatField(null=True, blank=True)
    bmi = models.FloatField(null=True, blank=True)
    visceral_fat = models.FloatField(null=True, blank=True)
    tbw = models.FloatField(null=True, blank=True)
    protein = models.FloatField(null=True, blank=True)
    minerals = models.FloatField(null=True, blank=True)
    body_fat_mass = models.FloatField(null=True, blank=True)

    def __str__(self):
        return f"InBody Report {self.id} for {self.user.email}"
