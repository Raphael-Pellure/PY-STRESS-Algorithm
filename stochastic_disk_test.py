import numpy as np
import cv2
import matplotlib.pyplot as plt
import time

def stochastic_disk_test(img, p0, R, M):
    sample = np.zeros(M)  # Initialize the sample array
    positions = [p0]      # Store positions of the samples
    p0_val = img[p0[0], p0[1]]  # Value at the initial point
    sample[0] = p0_val  # Set the first sample to the value at p0

    for i in range(1, M):
        while True:
            x = np.random.randint(-R, R + 1)
            y = np.random.randint(-R, R + 1)
            sample_point = (p0[0] + x, p0[1] + y)

            if (0 <= sample_point[0] < img.shape[0] and
                0 <= sample_point[1] < img.shape[1] and
                sample_point != p0):
                
                distance = np.sqrt(x**2 + y**2)
                #probability = np.exp(-distance / R)
                probability = 1/distance
                

                if np.random.rand() < probability and distance <= R:
                    sample[i] = img[sample_point[0], sample_point[1]]
                    positions.append(sample_point)
                    break

    return sample, positions

if __name__ == "__main__":
    img_path = "Data/amelioration_contraste/low/493.png"  
    img_original = cv2.imread(img_path)
    img_grayscale = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
    
    p0 = (350, 550)  
    R = 100          
    M = 20           

    start_time = time.time()
    sample, positions = stochastic_disk_test(img_grayscale, p0, R, M)
    end_time = time.time()

    elapsed_time = end_time - start_time
    print("Elapsed time:", 1000 * elapsed_time, "ms")
    print("Sample values:", sample)

    # Plot sample positions
    y_coords, x_coords = zip(*positions)  # Attention: rows = y, cols = x
    plt.figure(figsize=(6, 6))
    plt.imshow(img_grayscale, cmap='gray')
    plt.scatter(p0[1], p0[0], c='red', label='Center (p0)', marker='x')
    plt.scatter(x_coords, y_coords, c='lime', label='Sample Points', alpha=0.6)
    circle = plt.Circle((p0[1], p0[0]), R, color='red', fill=False, linestyle='-')
    plt.gca().add_patch(circle)
    plt.legend()
    plt.title("Distribution des points échantillonnés")
    plt.axis('off')
    plt.show()
