import tkinter as tk
from tkinter import filedialog
from PIL import ImageTk, Image
import numpy as np
from keras.models import load_model
import pickle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt


model = load_model('my_model.h5')

try:
    with open("history.pkl", "rb") as f:
        history = pickle.load(f)
except:
    print("No history.pkl found, using dummy history")
    history = {
        'accuracy': [0.1,0.3,0.5,0.6,0.7],
        'val_accuracy': [0.1,0.25,0.45,0.55,0.65],
        'loss': [2.0,1.5,1.0,0.7,0.5],
        'val_loss': [2.1,1.6,1.1,0.8,0.6]
    }

# ---------------------------
# Dictionary lớp biển báo
# ---------------------------
classes = {1:'Speed limit (20km/h)',2:'Speed limit (30km/h)',3:'Speed limit (50km/h)',
           4:'Speed limit (60km/h)',5:'Speed limit (70km/h)',6:'Speed limit (80km/h)',
           7:'End of speed limit (80km/h)',8:'Speed limit (100km/h)',9:'Speed limit (120km/h)',
           10:'No passing',11:'No passing veh over 3.5 tons',12:'Right-of-way at intersection',
           13:'Priority road',14:'Yield',15:'Stop',16:'No vehicles',17:'Veh > 3.5 tons prohibited',
           18:'No entry',19:'General caution',20:'Dangerous curve left',21:'Dangerous curve right',
           22:'Double curve',23:'Bumpy road',24:'Slippery road',25:'Road narrows on the right',
           26:'Road work',27:'Traffic signals',28:'Pedestrians',29:'Children crossing',
           30:'Bicycles crossing',31:'Beware of ice/snow',32:'Wild animals crossing',
           33:'End speed + passing limits',34:'Turn right ahead',35:'Turn left ahead',
           36:'Ahead only',37:'Go straight or right',38:'Go straight or left',39:'Keep right',
           40:'Keep left',41:'Roundabout mandatory',42:'End of no passing',
           43:'End no passing veh > 3.5 tons'}

# ---------------------------
# GUI setup
# ---------------------------
top = tk.Tk()
top.title("Traffic Sign Recognition")
top.geometry('1200x700')
top.configure(background='#ffffff')

# Frames trái (ảnh + predict) và phải (biểu đồ)
left_frame = tk.Frame(top, bg='#ffffff', width=400, height=700)
left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
right_frame = tk.Frame(top, bg='#ffffff', width=800, height=700)
right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

# ---------------------------
# Left frame: upload + predict
# ---------------------------
label = tk.Label(left_frame, background='#ffffff', font=('arial',15,'bold'))
sign_image = tk.Label(left_frame)
classify_b = None

def classify(file_path):
    image = Image.open(file_path).convert('RGB')
    image = image.resize((30,30))
    image = np.expand_dims(np.array(image), axis=0)
    pred_probabilities = model.predict(image)[0]
    pred = pred_probabilities.argmax(axis=-1)
    sign = classes[pred+1]
    label.configure(foreground='#011638', text=sign)

def show_classify_button(file_path):
    global classify_b
    if classify_b is not None:
        classify_b.destroy()
    
    classify_b = tk.Button(left_frame, text="Predict", command=lambda: classify(file_path),
                           padx=10, pady=5, background='#c71b20', foreground='white', font=('arial',10,'bold'))
    classify_b.pack(pady=10)

def upload_image():
    try:
        file_path = filedialog.askopenfilename()
        uploaded = Image.open(file_path)
        uploaded.thumbnail((300,300))
        im = ImageTk.PhotoImage(uploaded)
        sign_image.configure(image=im)
        sign_image.image = im
        label.configure(text='')
        show_classify_button(file_path)
    except:
        pass

upload_btn = tk.Button(left_frame, text="Upload Image", command=upload_image,
                       padx=10, pady=5, background='#c71b20', foreground='white', font=('arial',10,'bold'))
upload_btn.pack(pady=20)

sign_image.pack(pady=20)
label.pack(pady=10)

heading = tk.Label(left_frame, text="Traffic Sign Recognition", pady=10, font=('arial',16,'bold'),
                   background='#ffffff', foreground='#364156')
heading.pack(pady=10)

# ---------------------------
# Right frame: plot history
# ---------------------------
fig, (ax1, ax2) = plt.subplots(1,2, figsize=(8,4))

ax1.plot(history['accuracy'], label='Training Accuracy')
ax1.plot(history['val_accuracy'], label='Validation Accuracy')
ax1.set_title('Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()

ax2.plot(history['loss'], label='Training Loss')
ax2.plot(history['val_loss'], label='Validation Loss')
ax2.set_title('Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()

canvas = FigureCanvasTkAgg(fig, master=right_frame)
canvas.draw()
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

top.mainloop()
