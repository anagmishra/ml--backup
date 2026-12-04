import matplotlib.pyplot as plt
import numpy as np

# Set up canvas with wider axis limits for a more zoomed-out view
fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# Define x range for plotting
x = np.linspace(0, 20, 100)

# Linear equations
ad = 9 - 0.5 * x
sras1 = 1.5 + 0.4 * x
sras2 = 3.5 + 0.4 * x

# Plot curves
ax.plot(x, ad, color='#4A90E2', linewidth=2.5, label='AD')
ax.plot(x, sras1, color='#D0021B', linewidth=2.5, label='SRAS₁')
ax.plot(x, sras2, color='#F5A623', linewidth=2.5, label='SRAS₂')

# Intersection / Equilibrium Points
x_eq1, y_eq1 = 8.33, 4.83
x_eq2, y_eq2 = 6.11, 5.94
y_eq3 = 3.5 + 0.4 * x_eq1  # 6.83

# Draw dotted guide lines
ax.vlines(x=x_eq1, ymin=0, ymax=y_eq3, colors='black', linestyles='dotted', linewidth=1.8)
ax.vlines(x=x_eq2, ymin=0, ymax=y_eq2, colors='black', linestyles='dotted', linewidth=1.8)

ax.hlines(y=y_eq1, xmin=0, xmax=x_eq1, colors='black', linestyles='dotted', linewidth=1.8)
ax.hlines(y=y_eq2, xmin=0, xmax=x_eq2, colors='black', linestyles='dotted', linewidth=1.8)
ax.hlines(y=y_eq3, xmin=0, xmax=x_eq1, colors='black', linestyles='dotted', linewidth=1.8)

# Plot equilibrium points
ax.scatter([x_eq1, x_eq2, x_eq1], [y_eq1, y_eq2, y_eq3], color=['#4A90E2', '#4A90E2', '#F5A623'], zorder=5, s=35)

# Shift Arrow
ax.annotate('', xy=(7.0, 6.2), xytext=(8.1, 6.2),
            arrowprops=dict(facecolor='black', edgecolor='black', arrowstyle='->', lw=2))

# Text Labels for Curves
ax.text(14.5, 1.7, 'AD', fontsize=11, fontweight='bold', color='#333333')
ax.text(14.0, 7.1, r'$\mathbf{SRAS_1}$', fontsize=11, color='#333333')
ax.text(12.5, 8.5, r'$\mathbf{SRAS_2}$', fontsize=11, color='#333333')

# Axis Tick Labels
ax.text(-0.6, y_eq1, r'$PL_1$', fontsize=11, fontweight='bold', va='center')
ax.text(-0.6, y_eq2, r'$PL_2$', fontsize=11, fontweight='bold', va='center')
ax.text(-0.6, y_eq3, r'$PL_3$', fontsize=11, fontweight='bold', va='center')

ax.text(x_eq2, -0.4, r'$Y_2$', fontsize=11, fontweight='bold', ha='center')
ax.text(x_eq1, -0.4, r'$Y_1$', fontsize=11, fontweight='bold', ha='center')

# Wider limits to ensure plenty of margin space around the graph
ax.set_xlim(0, 18)
ax.set_ylim(0, 13)

# Axis labels & Title
ax.set_xlabel('rGDP', fontsize=12, fontweight='bold', labelpad=12)
ax.set_ylabel('Price Level', fontsize=12, fontweight='bold', labelpad=12)
ax.set_title("Iran's economy in July", fontsize=15, fontweight='bold', pad=18)

# Grid lines and spines
ax.grid(True, which='both', axis='y', color='#E5E5E5', linestyle='-', linewidth=1)
ax.set_axisbelow(True)

ax.spines['left'].set_color('black')
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_color('black')
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()

# Save the image file locally
filename = "irans_economy_in_july_extra_padded.png"
plt.savefig(filename, dpi=300)
print(f"Success! Extra-padded diagram saved as '{filename}' in your working directory.")

plt.show()