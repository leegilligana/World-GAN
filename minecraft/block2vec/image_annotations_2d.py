from typing import List
import numpy as np
from matplotlib.axes import Axes
from matplotlib import offsetbox

class ImageAnnotations2D:
    def __init__(self, xy, imgs: List[np.ndarray], labels: List[str], ax: Axes):
        """
        xy: (N, 2) array of coordinates
        imgs: List of numpy arrays (textures)
        labels: List of strings (block names)
        ax: The matplotlib 2D axes
        """
        self.xy = xy
        self.imgs = imgs
        self.labels = labels
        self.ax = ax
        self.annot = []

        for coord, im, label in zip(self.xy, self.imgs, self.labels):
            self.annot.append(self.add_image(im, coord))
            self.annot.append(self.add_label(label, coord))

    def add_image(self, arr, xy):
        """ Place a block texture as an annotation at position xy """
        im = offsetbox.OffsetImage(arr, zoom=1.0) # Adjust zoom if textures are too small/large
        ab = offsetbox.AnnotationBbox(im, xy, 
                                     xycoords='data', 
                                     pad=0, 
                                     frameon=False)
        self.ax.add_artist(ab)
        return ab

    def add_label(self, label, xy):
        """ Place a text label as an annotation at position xy """
        text = offsetbox.TextArea(label)
        ab = offsetbox.AnnotationBbox(text, xy,
                                     xybox=(0, 12), # 12 points above the image
                                     xycoords='data',
                                     boxcoords="offset points",
                                     frameon=True,
                                     bboxprops=dict(alpha=0.5)) # Semi-transparent background
        self.ax.add_artist(ab)
        return ab 