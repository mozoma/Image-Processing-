
# PART 1

import os
import threading
import cv2
import numpy as np
import tkinter as tk
import ttkbootstrap as tb
import matplotlib.pyplot as plt

from tkinter import filedialog
from tkinter import messagebox
from PIL import Image
from PIL import ImageTk
from ttkbootstrap.constants import *
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier


def cv_to_pil(img):
    if img is None:
        return None
    
    if len(img.shape) == 3:
        return Image.fromarray(
            cv2.cvtColor(
                img, 
                cv2.COLOR_BGR2RGB
            )
        )
    else:
        return Image.fromarray(img)


def make_thumbnail(img, size=(100, 80)):
    pil = cv_to_pil(img)
    pil = pil.resize(
        size, 
        Image.LANCZOS
    )
    return ImageTk.PhotoImage(pil)


class ImageProcessingGUI:

    def __init__(self):
        self.app = tb.Window(
            themename="flatly"
        )
        self.app.title(
            "Ultimate Digital Image Processing GUI - Enhanced"
        )
        self.app.geometry(
            "1500x950"
        )
        
        self.src = None
        self.proc = None
        self.history = []
        self.history_idx = -1
        self.thumbnails = {}
        self.workflow_images = {}
        
        self.build_ui()
        self.app.mainloop()



# PART 2

    def push_history(self, img):
        self.history = self.history[:self.history_idx + 1]
        
        self.history.append(
            img.copy()
        )
        
        self.history_idx += 1


    def undo(self):
        if self.history_idx > 0:
            self.history_idx -= 1
            
            self.proc = self.history[self.history_idx].copy()
            
            self.update_display(
                "Undo"
            )


    def redo(self):
        if self.history_idx < len(self.history) - 1:
            self.history_idx += 1
            
            self.proc = self.history[self.history_idx].copy()
            
            self.update_display(
                "Redo"
            )


    def grayscale(self, img):
        return cv2.cvtColor(
            img, 
            cv2.COLOR_BGR2GRAY
        )


    def equalize(self, img):
        if len(img.shape) == 2:
            g = img
        else:
            g = self.grayscale(img)
            
        return cv2.equalizeHist(g)


    def negative(self, img):
        return 255 - img


    def low_pass_filter(self, img):
        return cv2.blur(
            img, 
            (5, 5)
        )


    def high_pass_filter(self, img):
        if len(img.shape) == 3:
            gray = cv2.cvtColor(
                img, 
                cv2.COLOR_BGR2GRAY
            )
        else:
            gray = img
            
        lap = cv2.Laplacian(
            gray, 
            cv2.CV_64F
        )
        
        return cv2.convertScaleAbs(lap)



# PART 3

    def average_filter(self, img):
        kernel = np.ones(
            (5, 5), 
            np.float32
        ) / 25
        
        return cv2.filter2D(
            img, 
            -1, 
            kernel
        )


    def shrink(self, img, ratio):
        if ratio <= 0: 
            return img
            
        h, w = img.shape[:2]
        
        return cv2.resize(
            img, 
            (int(w * ratio), int(h * ratio)), 
            interpolation=cv2.INTER_AREA
        )


    def brightness_contrast(self, img, b, c):
        out = img.astype(np.float32) * c + b
        
        return np.clip(
            out, 
            0, 
            255
        ).astype(np.uint8)


    def rotate(self, img, ang):
        h, w = img.shape[:2]
        
        M = cv2.getRotationMatrix2D(
            (w // 2, h // 2), 
            ang, 
            1.0
        )
        
        return cv2.warpAffine(
            img, 
            M, 
            (w, h), 
            borderMode=cv2.BORDER_REPLICATE
        )


    def update_display(self, title=""):
        if self.proc is None:
            self.main_panel.config(
                image=''
            )
            self.main_title.config(
                text="No Image"
            )
            return
            
        pil = cv_to_pil(self.proc)
        
        pil.thumbnail(
            (900, 700)
        )
        
        tkimg = ImageTk.PhotoImage(pil)
        
        self.main_panel.config(
            image=tkimg
        )
        self.main_panel.image = tkimg
        
        self.main_title.config(
            text=title
        )
        
        self.update_stats()


    def update_stats(self):
        if self.proc is None:
            self.stats_var.set(
                "No image."
            )
            return
            
        if len(self.proc.shape) == 2:
            arr = self.proc
        else:
            arr = self.grayscale(self.proc)
            
        self.stats_var.set(
            f"Mean: {np.mean(arr):.2f}   Min: {np.min(arr)}   Max: {np.max(arr)}   Std: {np.std(arr):.2f}"
        )
        
        self.draw_hist(arr)


    def draw_hist(self, arr):
        for w in self.hist_canvas.winfo_children(): 
            w.destroy()
            
        fig, ax = plt.subplots(
            figsize=(5, 3)
        )
        
        hist = cv2.calcHist(
            [arr], 
            [0], 
            None, 
            [256], 
            [0, 256]
        )
        
        ax.plot(
            hist, 
            color='#2c3e50'
        )
        ax.set_facecolor("#ecf0f1")
        fig.patch.set_facecolor("#ecf0f1")
        
        canvas = FigureCanvasTkAgg(
            fig, 
            master=self.hist_canvas
        )
        canvas.draw()
        
        canvas.get_tk_widget().pack(
            fill="both", 
            expand=True
        )
        
        plt.close(fig)



# PART 4

    def add_workflow(self, name, img):
        self.workflow_images[name] = img.copy()
        
        self.thumbnails[name] = make_thumbnail(img)
        
        self.redraw_workflow()


    def redraw_workflow(self):
        for w in self.workflow_frame.winfo_children(): 
            w.destroy()
            
        for step, th in self.thumbnails.items():
            frm = tb.Frame(
                self.workflow_frame, 
                bootstyle="light"
            )
            frm.pack(
                side="left", 
                padx=5, 
                pady=5
            )
            
            lbl = tb.Label(
                frm, 
                image=th
            )
            lbl.image = th
            lbl.pack(
                padx=2, 
                pady=2
            )
            
            tb.Label(
                frm, 
                text=step, 
                font=("Helvetica", 9, "bold")
            ).pack()
            
            lbl.bind(
                "<Button-1>", 
                lambda e, s=step: self.restore_step(s)
            )


    def restore_step(self, step):
        if step in self.workflow_images:
            self.proc = self.workflow_images[step].copy()
            
            self.push_history(self.proc)
            
            self.update_display(
                f"Restored: {step}"
            )


    def apply_kmeans_knn(self):
        def task():
            if self.src is None: 
                return
                
            self.status.set("Processing AI...")
            
            gray = self.grayscale(self.src)
            eq = cv2.equalizeHist(gray)
            pixels = eq.reshape(-1, 1)
            
            km = KMeans(
                n_clusters=3, 
                random_state=42
            ).fit(pixels)
            labels = km.labels_
            
            coords = np.indices(gray.shape).reshape(2, -1).T
            
            knn = KNeighborsClassifier(
                n_neighbors=3
            )
            knn.fit(coords, labels)
            
            pred = knn.predict(coords).reshape(gray.shape)
            
            colors = [
                (255, 0, 0), 
                (0, 255, 0), 
                (0, 0, 255)
            ]
            
            out = np.zeros(
                (gray.shape[0], gray.shape[1], 3), 
                dtype=np.uint8
            )
            
            for i, c in enumerate(colors): 
                out[pred == i] = c
                
            self.proc = out
            self.push_history(self.proc)
            
            self.update_display("Classified")
            self.add_workflow("Classified", self.proc)
            
            self.status.set("Done.")
            
        threading.Thread(target=task).start()



# PART 5

    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.png *.bmp")]
        )
        
        if not path: 
            return
            
        img = cv2.imread(path)
        
        if img is None: 
            return
            
        self.src = img
        self.proc = img.copy()
        
        self.push_history(self.proc)
        
        self.update_display("Original")
        self.add_workflow("Original", self.src)
        
        self.status.set(
            f"Loaded: {os.path.basename(path)}"
        )


    def save_image(self):
        if self.proc is None: 
            return
            
        path = filedialog.asksaveasfilename(
            defaultextension=".png"
        )
        
        if path:
            cv2.imwrite(path, self.proc)
            messagebox.showinfo("Saved", "Success!")


    def save_pdf(self):
        if self.src is None: 
            return
            
        path = filedialog.asksaveasfilename(
            defaultextension=".pdf"
        )
        
        if not path: 
            return
            
        with PdfPages(path) as pdf:
            for step, img in self.workflow_images.items():
                pil = cv_to_pil(img)
                arr = np.array(pil)
                
                if len(arr.shape) == 3:
                    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                else:
                    gray = arr
                    
                fig, (ax1, ax2) = plt.subplots(
                    1, 
                    2, 
                    figsize=(12, 5)
                )
                
                ax1.imshow(pil)
                ax1.axis("off")
                ax1.set_title(step)
                
                hist = cv2.calcHist(
                    [gray], 
                    [0], 
                    None, 
                    [256], 
                    [0, 256]
                )
                
                ax2.plot(hist)
                ax2.set_title("Hist")
                
                pdf.savefig(fig)
                plt.close(fig)
                
        messagebox.showinfo("Saved", "Report Done.")


    def apply_grayscale(self): 
        self._run_op(self.grayscale, "Grayscale")
        
    def apply_equalize(self): 
        self._run_op(self.equalize, "Equalized")
        
    def apply_negative(self): 
        self._run_op(self.negative, "Negative")
        
    def apply_low_pass(self): 
        self._run_op(self.low_pass_filter, "Low Pass")
        
    def apply_high_pass(self): 
        self._run_op(self.high_pass_filter, "High Pass")
    
    def _run_op(self, func, name):
        if self.src is None: 
            return
            
        if name == "Grayscale":
            target = self.src
        else:
            target = self.proc
            
        self.proc = func(target)
        
        self.push_history(self.proc)
        
        self.update_display(name)
        self.add_workflow(name, self.proc)



# PART 6

    def apply_avg_filter(self): 
        self._run_op(self.average_filter, "Avg Filter")


    def apply_shrink(self, _=None):
        if self.proc is None: 
            return
            
        self.proc = self.shrink(
            self.src, 
            self.shrink_var.get() / 100
        )
        
        self.push_history(self.proc)
        self.update_display(f"Shrink")
        self.add_workflow("Shrink", self.proc)


    def apply_brightness(self, _=None):
        if self.proc is None: 
            return
            
        self.proc = self.brightness_contrast(
            self.src, 
            self.brightness_var.get(), 
            self.contrast_var.get()
        )
        
        self.push_history(self.proc)
        self.update_display("Brightness")
        self.add_workflow("Brightness", self.proc)


    def apply_rotate(self, _=None):
        if self.proc is None: 
            return
            
        self.proc = self.rotate(
            self.src, 
            self.rotate_var.get()
        )
        
        self.push_history(self.proc)
        self.update_display(f"Rotate")
        self.add_workflow("Rotate", self.proc)


    def reset(self):
        if self.src is None: 
            return
            
        self.proc = self.src.copy()
        
        self.push_history(self.proc)
        
        self.update_display("Reset")
        self.add_workflow("Original", self.src)


    def build_ui(self):
        toolbar = tb.Frame(
            self.app, 
            padding=10, 
            bootstyle="light"
        )
        toolbar.pack(
            fill="x", 
            side="top"
        )
        
        tb.Button(
            toolbar, 
            text="📂 Load", 
            bootstyle="primary-outline", 
            command=self.load_image
        ).pack(side="left", padx=5)
        
        tb.Button(
            toolbar, 
            text="💾 Save", 
            bootstyle="success-outline", 
            command=self.save_image
        ).pack(side="left", padx=5)
        
        tb.Separator(
            toolbar, 
            orient="vertical"
        ).pack(side="left", fill="y", padx=10)
        
        tb.Button(
            toolbar, 
            text="⏪ Undo", 
            bootstyle="warning-outline", 
            command=self.undo
        ).pack(side="left", padx=5)
        
        tb.Button(
            toolbar, 
            text="⏩ Redo", 
            bootstyle="warning-outline", 
            command=self.redo
        ).pack(side="left", padx=5)
        
        tb.Separator(
            toolbar, 
            orient="vertical"
        ).pack(side="left", fill="y", padx=10)
        
        tb.Button(
            toolbar, 
            text="🔄 Reset", 
            bootstyle="danger-outline", 
            command=self.reset
        ).pack(side="left", padx=5)
        
        tb.Button(
            toolbar, 
            text="📄 PDF", 
            bootstyle="info-outline", 
            command=self.save_pdf
        ).pack(side="left", padx=15)
        
        self.status = tk.StringVar(value="Ready")
        
        tb.Label(
            toolbar, 
            textvariable=self.status, 
            bootstyle="secondary"
        ).pack(side="right", padx=15)


        left = tb.Frame(
            self.app, 
            padding=15, 
            width=320, 
            bootstyle="bg"
        )
        left.pack(
            side="left", 
            fill="y"
        )
        left.pack_propagate(False)
        
        tb.Label(
            left, 
            text="Controls Panel", 
            font=("Helvetica", 16, "bold"), 
            bootstyle="primary"
        ).pack(pady=(0, 20))


        adj_frame = tb.Labelframe(
            left, 
            text=" Adjust ", 
            padding=10, 
            bootstyle="info"
        )
        adj_frame.pack(fill="x", pady=10)
        
        self.brightness_var = tk.IntVar(value=0)
        self.contrast_var = tk.DoubleVar(value=1.0)
        
        tb.Label(adj_frame, text="Brightness").pack(anchor="w")
        tb.Scale(
            adj_frame, 
            from_=-100, 
            to=100, 
            variable=self.brightness_var, 
            bootstyle="info", 
            command=self.apply_brightness
        ).pack(fill="x")
        
        tb.Label(adj_frame, text="Contrast").pack(anchor="w")
        tb.Scale(
            adj_frame, 
            from_=0.5, 
            to=3.0, 
            variable=self.contrast_var, 
            bootstyle="info", 
            command=self.apply_brightness
        ).pack(fill="x")



# PART 7

        geo_frame = tb.Labelframe(
            left, 
            text=" Geometry ", 
            padding=10, 
            bootstyle="warning"
        )
        geo_frame.pack(fill="x", pady=10)
        
        self.shrink_var = tk.IntVar(value=50)
        self.rotate_var = tk.IntVar(value=0)
        
        tb.Label(geo_frame, text="Shrink %").pack(anchor="w")
        tb.Scale(
            geo_frame, 
            from_=10, 
            to=100, 
            variable=self.shrink_var, 
            bootstyle="warning", 
            command=self.apply_shrink
        ).pack(fill="x")
        
        tb.Label(geo_frame, text="Rotate °").pack(anchor="w")
        tb.Scale(
            geo_frame, 
            from_=-180, 
            to=180, 
            variable=self.rotate_var, 
            bootstyle="warning", 
            command=self.apply_rotate
        ).pack(fill="x")


        fil_frame = tb.Labelframe(
            left, 
            text=" Basic Filters ", 
            padding=10, 
            bootstyle="success"
        )
        fil_frame.pack(fill="x", pady=10)
        fil_frame.columnconfigure((0,1), weight=1)
        
        tb.Button(
            fil_frame, 
            text="Grayscale", 
            bootstyle="secondary-outline", 
            command=self.apply_grayscale
        ).grid(row=0, column=0, sticky="ew", padx=2)
        
        tb.Button(
            fil_frame, 
            text="Negative", 
            bootstyle="dark-outline", 
            command=self.apply_negative
        ).grid(row=0, column=1, sticky="ew", padx=2)
        
        tb.Button(
            fil_frame, 
            text="Equalize", 
            bootstyle="info-outline", 
            command=self.apply_equalize
        ).grid(row=1, column=0, sticky="ew", padx=2)
        
        tb.Button(
            fil_frame, 
            text="KNN + KMeans", 
            bootstyle="primary", 
            command=self.apply_kmeans_knn
        ).grid(row=1, column=1, sticky="ew", padx=2)


        spat_frame = tb.Labelframe(
            left, 
            text=" Spatial Filters ", 
            padding=10, 
            bootstyle="primary"
        )
        spat_frame.pack(fill="x", pady=10)
        spat_frame.columnconfigure((0,1), weight=1)
        
        tb.Button(
            spat_frame, 
            text="Low Pass", 
            bootstyle="info-outline", 
            command=self.apply_low_pass
        ).grid(row=0, column=0, sticky="ew", padx=2)
        
        tb.Button(
            spat_frame, 
            text="High Pass", 
            bootstyle="danger-outline", 
            command=self.apply_high_pass
        ).grid(row=0, column=1, sticky="ew", padx=2)
        
        tb.Button(
            spat_frame, 
            text="Avg Blur", 
            bootstyle="success-outline", 
            command=self.apply_avg_filter
        ).grid(row=1, column=0, columnspan=2, sticky="ew", padx=2, pady=3)


        display = tb.Frame(
            self.app, 
            padding=10
        )
        display.pack(
            fill="both", 
            expand=True
        )
        
        self.main_title = tb.Label(
            display, 
            text="Ultimate Image Processor", 
            font=("Helvetica", 18, "bold")
        )
        self.main_title.pack(pady=10)
        
        panel_frame = tb.Frame(
            display, 
            bootstyle="light", 
            padding=2
        )
        panel_frame.pack(
            expand=True, 
            fill="both"
        )
        
        self.main_panel = tb.Label(panel_frame)
        self.main_panel.pack(expand=True)


        bottom_tabs = tb.Notebook(
            self.app, 
            height=250, 
            bootstyle="light"
        )
        bottom_tabs.pack(
            fill="x", 
            side="bottom", 
            padx=10, 
            pady=10
        )
        
        wf_tab = tb.Frame(
            bottom_tabs, 
            padding=10
        )
        bottom_tabs.add(
            wf_tab, 
            text="Workflow"
        )
        
        self.workflow_frame = tb.Frame(wf_tab)
        self.workflow_frame.pack(
            fill="x", 
            anchor="w"
        )
        
        st_tab = tb.Frame(
            bottom_tabs, 
            padding=10
        )
        bottom_tabs.add(
            st_tab, 
            text="Analysis"
        )
        
        st_l = tb.Frame(st_tab)
        st_l.pack(
            side="left", 
            fill="both", 
            expand=True
        )
        
        self.stats_var = tk.StringVar(value="Load image for stats")
        
        tb.Label(
            st_l, 
            textvariable=self.stats_var, 
            font=("Consolas", 11), 
            bootstyle="secondary"
        ).pack(padx=20, pady=20)
        
        self.hist_canvas = tb.Frame(
            st_tab, 
            width=400
        )
        self.hist_canvas.pack(
            side="right", 
            fill="y", 
            padx=10
        )


if __name__ == "__main__":
    ImageProcessingGUI()

