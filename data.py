from roboflow import Roboflow
rf = Roboflow(api_key="Eqw4EarXbKIvNR4mp84g")
project = rf.workspace("ua-rsxzm").project("documentdetectionmultimedia")
version = project.version(8)
dataset = version.download("yolov8")