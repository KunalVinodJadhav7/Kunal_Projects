# activity_db/forms.py

from django import forms

class ActivityForm(forms.Form):
    feature1 = forms.FloatField(label="Feature 1")
    feature2 = forms.FloatField(label="Feature 2")
    feature3 = forms.FloatField(label="Feature 3")
    feature4 = forms.FloatField(label="Feature 4")
    feature5 = forms.FloatField(label="Feature 5")
    feature6 = forms.FloatField(label="Feature 6")