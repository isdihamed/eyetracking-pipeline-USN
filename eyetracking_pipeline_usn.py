"""
Copyright (c) 2026 Isdihar Hamed
Geneva University Hospitals (HUG)
Licensed under the MIT License (see LICENSE file).

Pipeline Eye Tracking NSU - v13
===============================
Same workflow as v11 (4 clicks to locate the tablet, ORB + RANSAC picture
recognition, frame-by-frame check of the tablet corners, Tobii I-VT filter).

Changes from v11
----------------
1. A fixation is cut when the gaze signal is missing for more than
   TOBII_GAP_MAX_MS (75 ms), as in the Tobii I-VT filter. In v11, samples
   without gaze were dropped and the samples before and after a gap of any
   length could end up in the same fixation, whose duration then included the
   gap (fixations of several seconds).
2. Fixations are detected on all gaze samples, including those falling
   outside the picture; fixations whose centre is outside the picture are
   removed afterwards. In v11, samples outside the picture were removed before
   the fixation detection, which created the same problem as point 1 when the
   participant looked away and came back.
3. A sample whose velocity cannot be computed (no neighbouring sample within
   TOBII_GAP_MAX_MS on either side) is not classified as fixation. In v11 its
   velocity stayed at 0, i.e. "fixation".
4. Picture onsets are refined frame by frame (every video frame, 40 ms at
   25 frames/s) around the onset found by the 0.5-s scan. In v11 the onset
   could be up to about 0.5 s late, so that the first fixation could be missed.
5. When two fixations are merged, the new centre is the duration-weighted mean
   of the two centres (v11: simple mean).
6. Video frames are read with OpenCV (no ffmpeg needed). Unused functions of
   earlier versions were removed.
7. Each fixation also stores the number of gaze samples and the longest gap
   between samples (n_samples, max_gap_ms), for quality control.
8. As in the Tobii I-VT filter, adjacent fixations are merged first and
   fixations shorter than FIXATION_MIN_MS (60 ms) are discarded afterwards.
   Earlier versions also discarded the pieces shorter than 60 ms before the
   merge, so that a fixation split in two short pieces by noise was lost.

Changes from v12
----------------
9.  Gaze-video synchronisation from the scene-video timestamps ('vts'
    records), as specified by Tobii for the Glasses 2: data time is a linear
    function of video time fitted on all 'vts' records of the recording.
    v11-v12 used the first 'evts' record, which belongs to the eye-camera
    video; checked on 76 recordings, this put the picture windows between
    -0.3 s and +1.4 s away from the true picture times (check_livedata.py),
    and in APA10_pre gave saccade latencies to picture onset of 10-115 ms
    (vts: median 250 ms, physiologically plausible).
10. Gaze samples flagged invalid by the eye tracker (status s != 0; their
    position is (0, 0)) are removed and treated as missing data.
11. Data quality: for each picture, the proportion of valid gaze samples
    (pct_valid) and the number of samples are saved in the CSV, so that
    pictures or sessions with poor tracking can be excluded.
12. Picture offsets are refined frame by frame, like the onsets.
13. The tablet corners are interpolated between the times of the two frames
    on which they were checked (v12 used the picture onset and offset).
14. The gap fill-in uses the median sampling interval of the recording
    (v12 assumed 10 ms).

Usage:
    python eyetracking_pipeline_usn.py              (all sessions not yet processed)
    python eyetracking_pipeline_usn.py APA10_pre    (one session only)

Outputs (new names, so that the earlier files are not overwritten):
- CSV  : resultats_eyetracking_v5.csv
- JSON : fixations_detaillees_v5.json
- Scanpaths : scanpaths_v5/
"""

import gzip, json, gc, os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('MacOSX')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from pathlib import Path
import cv2

# ─────────────────────────────────────────────
# PARAMETRES
# ─────────────────────────────────────────────

ROI_LEFT_MAX    = 855  / 2736
ROI_RIGHT_MIN   = 1881 / 2736
FIXATION_MIN_MS = 60
GRAND_SAUT_MS   = 5000

DISTANCE_CM         = 40
TOBII_GAP_MAX_MS    = 75
TOBII_VEL_WINDOW_MS = 20
TOBII_VEL_THRESHOLD = 30
TOBII_MERGE_TIME_MS = 75
TOBII_MERGE_ANGLE   = 0.5
TABLET_WIDTH_CM     = 26      # largeur image affichée (cm), hors bandes noires
TABLET_HEIGHT_CM    = 14.5    # hauteur image affichée (cm), hors bandes noires

DATA_DIR      = Path(".")
OUTPUT_CSV    = Path("resultats_eyetracking_v5.csv")
OUTPUT_JSON   = Path("fixations_detaillees_v5.json")
SCANPATH_DIR  = Path("scanpaths_v5")
REFERENCE_DIR = Path("images_reference")  # dossier des 10 images image1.png a image10.png

# ─────────────────────────────────────────────
# UTILITAIRES
# ─────────────────────────────────────────────

def fmt_bias(bias):
    try:
        if bias is None or (isinstance(bias, float) and np.isnan(bias)):
            return 'NA'
        return f'{float(bias):+.2f}'
    except:
        return 'NA'


def load_livedata(gz_path):
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def old_video_offset(lines):
    """Offset used up to v12 (first 'evts' record); printed for comparison only."""
    evts = sorted([r for r in lines if 'evts' in r], key=lambda r: r['ts'])
    if evts:
        return evts[0]['ts'] / 1000
    sig1 = sorted([r for r in lines if 'dir' in r and r.get('sig')==1], key=lambda r: r['ts'])
    return sig1[0]['ts'] / 1000 if sig1 else None


def video_to_data(lines):
    """
    v13 : conversion temps video (s) -> temps des donnees (ms), ajustee sur
    tous les enregistrements 'vts' (horodatage de la video de scene) :
    temps_donnees = a + b * vts. Retourne (fonction, a, b, n_vts).
    """
    v = np.array([(r["vts"] / 1000, r["ts"] / 1000) for r in lines
                  if "vts" in r and r.get("s", 0) == 0])
    if len(v) == 0:
        raise ValueError("aucun enregistrement 'vts' : synchronisation impossible")
    if len(v) == 1:
        a, b = v[0, 1] - v[0, 0], 1.0
    else:
        b, a = np.polyfit(v[:, 0], v[:, 1], 1)
    return (lambda t_sec: a + b * t_sec * 1000), a, b, len(v)


def extract_gaze_points(lines):
    """v13 : tous les points 'gp', avec le statut ; seuls s == 0 sont valides."""
    return pd.DataFrame([
        {"ts_ms": r["ts"]/1000, "x": r["gp"][0], "y": r["gp"][1],
         "valid": r.get("s", 0) == 0 and r["gp"][0] is not None}
        for r in lines if "gp" in r
    ])


# ─────────────────────────────────────────────
# EXTRACTION FRAMES
# ─────────────────────────────────────────────

def read_frame(video_path, t_sec):
    """Frame of the video at time t_sec (OpenCV, no ffmpeg needed)."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t_sec) * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def extract_frame(video_path, t_sec, out_path):
    frame = read_frame(video_path, t_sec)
    if frame is not None:
        cv2.imwrite(str(out_path), frame)


def video_duration(video_path):
    cap = cv2.VideoCapture(str(video_path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n / fps if fps else 0.0


# ─────────────────────────────────────────────
# TEMPLATE MATCHING — identification des images par comparaison
# ─────────────────────────────────────────────

# Detecteur ORB global (reconnaissance robuste a l angle/eclairage)
_ORB = cv2.ORB_create(nfeatures=1500)
_BF  = cv2.BFMatcher(cv2.NORM_HAMMING)


def load_reference_images():
    """
    Charge les images de reference et pre-calcule leurs descripteurs ORB.
    Les noms de fichiers servent d identifiants (ex: vaches.png -> 'vaches').
    Retourne {nom: (keypoints, descriptors)}.
    """
    refs = {}
    if not REFERENCE_DIR.exists():
        print(f"  ATTENTION : dossier {REFERENCE_DIR} introuvable")
        return refs
    for f in sorted(REFERENCE_DIR.glob("*.png")) + sorted(REFERENCE_DIR.glob("*.jpg")):
        img = cv2.imread(str(f))
        if img is None:
            continue
        gray = cv2.cvtColor(cv2.resize(img, (400, 300)), cv2.COLOR_BGR2GRAY)
        kp, des = _ORB.detectAndCompute(gray, None)
        refs[f.stem] = (kp, des)
    print(f"  -> {len(refs)} images de reference chargees : {list(refs.keys())}")
    return refs


def match_frame_to_reference(crop_bgr, refs):
    """
    Reconnaissance ORB + verification geometrique RANSAC.

    Detecte les points caracteristiques de la tablette redressee, les apparie
    a chaque reference (ratio test de Lowe), puis verifie que les
    correspondances forment une transformation geometrique coherente (RANSAC).

    Le nombre de correspondances VALIDES (inliers) est le score :
      - Vraie image -> beaucoup d inliers (souvent 100+)
      - Croix       -> tres peu (< 15), ne ressemble a aucune reference

    Robuste a l angle, l echelle, l eclairage et les reflets.
    Retourne (nom, n_inliers).
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    kp2, des2 = _ORB.detectAndCompute(gray, None)
    if des2 is None or len(kp2) < 10:
        return None, 0

    best_nom, best_inliers = None, 0
    for nom, (kp1, des1) in refs.items():
        if des1 is None:
            continue
        matches = _BF.knnMatch(des1, des2, k=2)
        good = []
        for mn in matches:
            if len(mn) == 2:
                m, nn = mn
                if m.distance < 0.75 * nn.distance:
                    good.append(m)
        if len(good) >= 8:
            src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            Hm, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            inliers = int(mask.sum()) if mask is not None else 0
        else:
            inliers = 0
        if inliers > best_inliers:
            best_inliers = inliers
            best_nom = nom
    return best_nom, best_inliers


def detect_image_blocks(video_path, duration, refs, corners, step=0.5, min_duree=5, seuil_match=30):
    """
    METHODE BETON (ORB + RANSAC) : detecte ET identifie les images.

    Pour chaque instant, on redresse la zone tablette et on compte les
    correspondances de points caracteristiques (ORB) geometriquement
    valides (RANSAC) avec chaque image de reference.
      - Vraie image  -> beaucoup de correspondances (souvent 100+)
      - Croix        -> tres peu (< 30), ne ressemble a aucune reference

    Un instant est "image" si le max depasse seuil_match (30). Les instants
    consecutifs identifies a la MEME image forment un bloc. Cela resout d un
    coup : les croix (exclues car peu de correspondances), et deux images
    differentes collees (le nom reconnu change -> deux blocs distincts).

    Robuste a l angle, l echelle, l eclairage, les reflets. Seuil universel,
    pas de recalibrage par patient. Valide sur APA10 (10 images correctes).
    """
    # Pour chaque instant (une vue toutes les `step` s) : identifier l image + score
    times, noms, scs = [], [], []
    cap = cv2.VideoCapture(str(video_path))
    next_t = 0.0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t >= duration:
            break
        if t + 1e-6 < next_t:
            continue
        next_t += step
        ok, img = cap.retrieve()
        if not ok or img is None:
            times.append(t); noms.append(None); scs.append(0); continue
        crop = crop_tablette(img, corners)
        nom, sc = match_frame_to_reference(crop, refs) if refs else (None, 0)
        times.append(t)
        noms.append(nom if sc >= seuil_match else None)  # None = croix/rien
        scs.append(sc)
    cap.release()

    n = len(times)
    print(f"     (scan {n} frames, seuil ORB = {seuil_match} correspondances)")

    # Regrouper les instants consecutifs portant le MEME nom d image
    blocks_raw, i = [], 0
    while i < n:
        if noms[i] is None:
            i += 1; continue
        j = i
        # etendre tant que c est la meme image (on tolere 1-2 trous isoles)
        cur = noms[i]
        last_match = i
        while j + 1 < n:
            nxt = noms[j+1]
            if nxt == cur:
                j += 1; last_match = j
            elif nxt is None and (j+1 - last_match) <= 3:
                j += 1  # petit trou tolere
            else:
                break
        blocks_raw.append((i, last_match, cur))
        i = j + 1

    # Garder les blocs assez longs
    blocks, pos = [], 0
    for z_start, z_end, nom in blocks_raw:
        duree = times[z_end] - times[z_start]
        if duree < min_duree:
            continue
        pos += 1
        # Debut affine image par image (v12) : entre la derniere vue sans
        # cette image et la premiere vue ou elle est reconnue
        t_prev = times[z_start - 1] if z_start > 0 else max(0.0, times[z_start] - step)
        t_onset = refine_onset(video_path, t_prev, times[z_start], nom, refs, corners, seuil_match)
        # Fin affinee image par image (v13) : entre la derniere vue ou l image
        # est reconnue et la vue suivante
        t_next = times[z_end + 1] if z_end + 1 < n else times[z_end] + step
        t_offset = refine_offset(video_path, times[z_end], t_next, nom, refs, corners, seuil_match)
        # score moyen du bloc (sur les frames qui matchent ce nom)
        sc_bloc = np.mean([scs[k] for k in range(z_start, z_end+1) if noms[k] == nom])
        blocks.append({
            "position":    pos,
            "t_start":     float(t_onset),
            "t_start_coarse": float(times[z_start]),
            "t_end":       float(t_offset),
            "t_end_coarse": float(times[z_end]),
            "image_nom":   nom,
            "match_score": round(float(sc_bloc), 3),
        })

    return blocks



def refine_onset(video_path, t_from, t_to, nom, refs, corners, seuil_match):
    """
    Premiere vue de la video (toutes les vues, 40 ms a 25 images/s) entre
    t_from et t_to ou l image `nom` est reconnue. Retourne t_to si aucune
    vue plus precoce n est reconnue.
    """
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t_from * 1000)
    onset = t_to
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > t_to + 1e-6:
            break
        ok, img = cap.retrieve()
        if not ok or img is None:
            continue
        n, sc = match_frame_to_reference(crop_tablette(img, corners), refs)
        if n == nom and sc >= seuil_match:
            onset = t
            break
    cap.release()
    return onset


def refine_offset(video_path, t_from, t_to, nom, refs, corners, seuil_match):
    """
    Derniere vue de la video (toutes les vues, 40 ms) entre t_from et t_to ou
    l image `nom` est encore reconnue (v13). Retourne t_from si aucune vue
    plus tardive n est reconnue. La fin = debut de la vue suivante (+1 vue).
    """
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t_from * 1000)
    last = t_from
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > t_to + 1e-6:
            break
        ok, img = cap.retrieve()
        if not ok or img is None:
            continue
        n, sc = match_frame_to_reference(crop_tablette(img, corners), refs)
        if n == nom and sc >= seuil_match:
            last = t
        elif t > t_from + 1e-6:
            break
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    return last + 1.0 / fps


def crop_tablette(frame_bgr, corners):
    """Redresse la zone tablette via homographie -> image 400x300 plate."""
    h, w = frame_bgr.shape[0], frame_bgr.shape[1]
    src = np.float32([
        [corners["top_left"][0]*w,     corners["top_left"][1]*h],
        [corners["top_right"][0]*w,    corners["top_right"][1]*h],
        [corners["bottom_right"][0]*w, corners["bottom_right"][1]*h],
        [corners["bottom_left"][0]*w,  corners["bottom_left"][1]*h],
    ])
    dst = np.float32([[0,0],[400,0],[400,300],[0,300]])
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame_bgr, H, (400, 300))


def preextract_all_frames(video_path, blocks, tmp_dir):
    """
    Pre-extrait les frames debut/fin de chaque bloc image detecte.
    DEBUT = t_start + 1s, FIN = t_end - 1s (bien dans l image, meme bloc).
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print("  -> Pre-extraction des frames...")
    frames_info = {}

    for blk in blocks:
        n       = blk["position"]
        t_debut = blk["t_start"] + 1.5
        t_fin   = blk["t_end"]   - 1.5
        if t_fin <= t_debut:
            mid = (blk["t_start"] + blk["t_end"]) / 2
            t_debut = mid - 0.5
            t_fin   = mid + 0.5

        path_debut = str(tmp_dir / f"img{n:02d}_debut.jpg")
        path_fin   = str(tmp_dir / f"img{n:02d}_fin.jpg")
        extract_frame(video_path, t_debut, path_debut)
        extract_frame(video_path, t_fin,   path_fin)

        frames_info[n] = {
            "path_debut":  path_debut,
            "path_fin":    path_fin,
            "t_debut_ms":  t_debut * 1000,
            "t_fin_ms":    t_fin   * 1000,
            "image_nom":   blk["image_nom"],
            "match_score": blk["match_score"],
            "exclue":      False,
        }
        print(f"     Position {n:02d} : {t_debut:.1f}s-{t_fin:.1f}s = {blk['image_nom']} (match {blk['match_score']:.2f}; "
              f"debut affine {blk['t_start']:.2f}s, scan {blk['t_start_coarse']:.2f}s; "
              f"fin affinee {blk['t_end']:.2f}s, scan {blk['t_end_coarse']:.2f}s)")

    print(f"     {len(frames_info)} images pretes !")
    return frames_info


# ─────────────────────────────────────────────
# GINPUT 4 COINS — 1 CLIC A LA FOIS
# ─────────────────────────────────────────────

COLORS_COINS = ['red', 'yellow', 'cyan', 'magenta']
LABELS_COINS = ['1-HG', '2-HD', '3-BD', '4-BG']


def cliquer_4_coins(img_path, label=""):
    """
    Demande 4 clics avec ginput configure pour Mac.
    mouse_add=1 (clic gauche ajoute), mouse_stop=None, mouse_pop=None
    -> AUCUN clic ne termine prematurement. On collecte jusqu a 4.
    Si moins de 4 -> redemande tout.
    """
    img = mpimg.imread(img_path)
    h, w = img.shape[0], img.shape[1]

    points_px = []
    while len(points_px) != 4:
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.imshow(img)
        fig.patch.set_facecolor("black")
        ax.set_title(
            f"{label}\n"
            "Cliquez 4 coins (clic GAUCHE) : HG -> HD -> BD -> BG",
            fontsize=12, color="yellow", fontweight='bold'
        )
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.2)

        # mouse_add=1 : seul le clic gauche ajoute un point
        # mouse_stop=3 : seul le clic DROIT arrete (jamais utilise ici)
        # mouse_pop=2 : clic milieu annule le dernier
        # Avec n=4, ginput s arrete a 4 clics gauche — les autres boutons sont neutres
        try:
            pts = plt.ginput(n=4, timeout=0,
                             mouse_add=1, mouse_stop=3, mouse_pop=2,
                             show_clicks=True)
        except TypeError:
            # Ancienne version matplotlib sans ces parametres
            pts = plt.ginput(n=4, timeout=0)

        plt.close('all')
        gc.collect()

        if len(pts) == 4:
            points_px = pts
            for i, p in enumerate(pts):
                print(f"     {LABELS_COINS[i]} : ({p[0]:.0f}, {p[1]:.0f}) OK")
        else:
            print(f"     {len(pts)} clic(s) au lieu de 4 — on RECOMMENCE")
            points_px = []

    return {
        "top_left":     (points_px[0][0]/w, points_px[0][1]/h),
        "top_right":    (points_px[1][0]/w, points_px[1][1]/h),
        "bottom_right": (points_px[2][0]/w, points_px[2][1]/h),
        "bottom_left":  (points_px[3][0]/w, points_px[3][1]/h),
    }


# ─────────────────────────────────────────────
# AFFICHAGE QUADRILATERE
# ─────────────────────────────────────────────

def draw_quad(ax, corners, img_w, img_h, color="lime"):
    pts = np.array([
        [corners["top_left"][0]     * img_w, corners["top_left"][1]     * img_h],
        [corners["top_right"][0]    * img_w, corners["top_right"][1]    * img_h],
        [corners["bottom_right"][0] * img_w, corners["bottom_right"][1] * img_h],
        [corners["bottom_left"][0]  * img_w, corners["bottom_left"][1]  * img_h],
    ])
    ax.add_patch(Polygon(pts, closed=True, lw=3, edgecolor=color, facecolor='none'))
    for pt, lbl in zip(pts, ['HG','HD','BD','BG']):
        ax.text(pt[0], pt[1], lbl, color=color, fontsize=9, fontweight='bold',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6))


# ─────────────────────────────────────────────
# VERIFICATION IMAGE PAR IMAGE
# ─────────────────────────────────────────────

def verify_tablet(frames_info, timeline, corners_init, participant, condition):
    """
    Verification depuis frames pre-extraites — instantane.
    Debut et fin = exactement les frames pre-extraites pour cette image.
    """
    tablets = {}
    corners = corners_init.copy()

    for img in timeline:
        n          = img["image_num"]

        # Sauter les images exclues (que de la croix)
        if frames_info[n].get("exclue", False):
            print(f"  Image {n}/10 : EXCLUE (croix) — passee")
            tablets[n] = {
                "debut": corners.copy(), "fin": corners.copy(),
                "start_ms": img["start_ms"], "end_ms": img["end_ms"],
                "img_w": 1, "img_h": 1, "exclue": True,
            }
            continue

        path_debut = frames_info[n]["path_debut"]
        path_fin   = frames_info[n]["path_fin"]

        # Afficher DEBUT et FIN de la meme image cote a cote
        im_debut = mpimg.imread(path_debut)
        im_fin   = mpimg.imread(path_fin)
        h, w     = im_debut.shape[0], im_debut.shape[1]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(
            f"{participant} — {condition} — Image {n}/10\n"
            "DEBUT (gauche) et FIN (droite) de la MEME image — cadre VERT bien aligne ?",
            fontsize=12, fontweight="bold"
        )
        for ax, im, lbl in zip(axes, [im_debut, im_fin], ["DEBUT", "FIN"]):
            ax.imshow(im)
            draw_quad(ax, corners, w, h)
            ax.set_title(lbl, fontsize=12, fontweight="bold")
            ax.axis("off")
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)

        print(f"\n  Image {n}/10 :")
        print("    O = cadre OK pour DEBUT et FIN")
        print("    D = recliquer le DEBUT seulement")
        print("    F = recliquer la FIN seulement")
        print("    T = recliquer DEBUT et FIN")
        print("    P = pause")
        print("    Q = quitter et sauvegarder")
        rep = input("  -> Choix (O/D/F/T/P/Q) : ").strip().upper()
        plt.close('all')
        gc.collect()

        if rep == "P":
            input("  PAUSE — Entree pour reprendre...")
            rep = input("  -> Choix (O/D/F/T) : ").strip().upper()

        if rep == "Q":
            for rem in timeline:
                if rem["image_num"] > n:
                    tablets[rem["image_num"]] = {
                        "debut": corners.copy(), "fin": corners.copy(),
                        "start_ms": rem["start_ms"], "end_ms": rem["end_ms"],
                        "img_w": w, "img_h": h,
                    }
            tablets[n] = {"debut": corners.copy(), "fin": corners.copy(),
                          "start_ms": img["start_ms"], "end_ms": img["end_ms"],
                          "img_w": w, "img_h": h}
            return tablets

        corners_debut = corners.copy()
        corners_fin   = corners.copy()

        if rep in ["D", "T"]:
            print(f"  -> Recliquez le DEBUT image {n} (frame gauche)...")
            corners_debut = cliquer_4_coins(
                path_debut,
                f"Image {n} — DEBUT"
            )

        if rep in ["F", "T"]:
            print(f"  -> Recliquez la FIN image {n} (frame droite)...")
            corners_fin = cliquer_4_coins(
                path_fin,
                f"Image {n} — FIN"
            )

        tablets[n] = {
            "debut":    corners_debut,
            "fin":      corners_fin,
            "start_ms": img["start_ms"],
            "end_ms":   img["end_ms"],
            "img_w":    w,
            "img_h":    h,
        }
        corners = corners_fin.copy()

    return tablets


# ─────────────────────────────────────────────
# TRANSFORMATION PERSPECTIVE
# ─────────────────────────────────────────────

def build_H(corners, img_w, img_h):
    src = np.float32([
        [corners["top_left"][0]     * img_w, corners["top_left"][1]     * img_h],
        [corners["top_right"][0]    * img_w, corners["top_right"][1]    * img_h],
        [corners["bottom_right"][0] * img_w, corners["bottom_right"][1] * img_h],
        [corners["bottom_left"][0]  * img_w, corners["bottom_left"][1]  * img_h],
    ])
    dst = np.float32([[0,0],[1,0],[1,1],[0,1]])
    H, _ = cv2.findHomography(src, dst)
    return H


def interp_corners(c1, c2, alpha):
    return {k: (c1[k][0]+alpha*(c2[k][0]-c1[k][0]),
                c1[k][1]+alpha*(c2[k][1]-c1[k][1])) for k in c1}


# ─────────────────────────────────────────────
# FILTRE I-VT TOBII
# ─────────────────────────────────────────────

def fill_gaps(df):
    if df.empty: return df
    ts, rows = df['ts_ms'].values, []
    step = float(np.median(np.diff(ts))) if len(ts) > 1 else 10.0   # v13
    step = step if step > 0 else 10.0
    for i in range(len(ts)-1):
        gap = ts[i+1]-ts[i]
        if 0 < gap <= TOBII_GAP_MAX_MS:
            k = max(1, int(round(gap/step)))
            for j in range(1, k):
                a = j / k
                row = {c: df.iloc[i][c]+a*(df.iloc[i+1][c]-df.iloc[i][c])
                       for c in df.columns}
                rows.append(row)
    if rows:
        df = pd.concat([df, pd.DataFrame(rows)]).sort_values('ts_ms').reset_index(drop=True)
    return df


def compute_velocity(df):
    """
    Vitesse angulaire (deg/s) sur une fenetre de TOBII_VEL_WINDOW_MS centree
    sur chaque echantillon. S il y a moins de 2 echantillons dans la fenetre,
    on utilise les echantillons voisins (avant et/ou apres) s ils sont a moins
    de TOBII_GAP_MAX_MS. Sinon la vitesse est inconnue (NaN) : l echantillon
    ne sera pas classe en fixation (v12 ; v11 mettait 0, donc "fixation").
    """
    ts, ax_, ay_ = df['ts_ms'].values, df['angle_x'].values, df['angle_y'].values
    n = len(df)
    vels = np.full(n, np.nan)
    half = TOBII_VEL_WINDOW_MS / 2
    lo = np.searchsorted(ts, ts - half, side='left')
    hi = np.searchsorted(ts, ts + half, side='right') - 1
    for i in range(n):
        a, b = lo[i], hi[i]
        if b - a < 1:
            a = i - 1 if i > 0 and ts[i] - ts[i-1] <= TOBII_GAP_MAX_MS else i
            b = i + 1 if i < n-1 and ts[i+1] - ts[i] <= TOBII_GAP_MAX_MS else i
            if a == b:
                continue
        dt = (ts[b] - ts[a]) / 1000
        if dt > 0:
            vels[i] = np.hypot(ax_[b] - ax_[a], ay_[b] - ay_[a]) / dt
    return vels


def merge_fixations(fixs):
    if len(fixs) < 2: return fixs
    merged = [fixs[0].copy()]
    for fix in fixs[1:]:
        prev = merged[-1]
        dt = fix['start_ms'] - prev['end_ms']
        # Distance en DEGRES d angle visuel (coherent avec TOBII_MERGE_ANGLE)
        da = np.sqrt((fix['angle_x']-prev['angle_x'])**2 +
                     (fix['angle_y']-prev['angle_y'])**2)
        if dt <= TOBII_MERGE_TIME_MS and da <= TOBII_MERGE_ANGLE:
            # moyenne ponderee par la duree (v12)
            w1, w2 = max(prev['duration'], 1e-9), max(fix['duration'], 1e-9)
            for k in ('center_x', 'center_y', 'angle_x', 'angle_y'):
                prev[k] = (prev[k]*w1 + fix[k]*w2) / (w1 + w2)
            prev['end_ms']     = fix['end_ms']
            prev['duration']   = prev['end_ms'] - prev['start_ms']
            prev['n_samples']  = prev['n_samples'] + fix['n_samples']
            prev['max_gap_ms'] = max(prev['max_gap_ms'], fix['max_gap_ms'], dt)
        else:
            merged.append(fix.copy())
    return merged


def roi_of(cx):
    return 'left' if cx <= ROI_LEFT_MAX else ('right' if cx >= ROI_RIGHT_MIN else 'centre')


def apply_ivt(df_img):
    """
    Filtre I-VT (parametres Tobii par defaut) sur TOUS les echantillons de
    l essai, y compris ceux hors de l image (v12). Les fixations dont le
    centre est hors de l image sont retirees a la fin.
    """
    if df_img.empty: return []
    df = df_img.copy().sort_values('ts_ms').reset_index(drop=True)
    df = fill_gaps(df)   # comble seulement les trous <= TOBII_GAP_MAX_MS
    df['angle_x'] = df['rel_x'].apply(lambda x: np.degrees(np.arctan2((x-.5)*TABLET_WIDTH_CM,  DISTANCE_CM)))
    df['angle_y'] = df['rel_y'].apply(lambda y: np.degrees(np.arctan2((y-.5)*TABLET_HEIGHT_CM, DISTANCE_CM)))
    df['vel']     = compute_velocity(df)
    df['is_fix']  = df['vel'] <= TOBII_VEL_THRESHOLD          # NaN -> False
    gap           = df['ts_ms'].diff() > TOBII_GAP_MAX_MS     # signal perdu (v12)
    df['block']   = ((df['is_fix'] != df['is_fix'].shift()) | gap).cumsum()

    blocks = []
    for _, blk in df.groupby('block'):
        if not blk['is_fix'].iloc[0]: continue
        dur = blk['ts_ms'].iloc[-1] - blk['ts_ms'].iloc[0]
        # pas de seuil de duree ici : comme dans Tobii, les fixations courtes
        # sont d abord fusionnees, puis celles < FIXATION_MIN_MS sont retirees
        cx = float(blk['rel_x'].mean())
        cy = float(blk['rel_y'].mean())
        blocks.append({'start_ms': float(blk['ts_ms'].iloc[0]),
                       'end_ms':   float(blk['ts_ms'].iloc[-1]),
                       'duration': dur, 'center_x': cx, 'center_y': cy,
                       'angle_x':  float(blk['angle_x'].mean()),
                       'angle_y':  float(blk['angle_y'].mean()),
                       'n_samples': int(len(blk)),
                       'max_gap_ms': float(blk['ts_ms'].diff().max()) if len(blk) > 1 else 0.0})

    if blocks: blocks = merge_fixations(blocks)
    fixs = []
    for f in blocks:
        if f['duration'] < FIXATION_MIN_MS:
            continue
        if not (0 <= f['center_x'] <= 1 and 0 <= f['center_y'] <= 1):
            continue                                  # fixation hors de l image
        f['ROI'] = roi_of(f['center_x'])
        fixs.append(f)
    return fixs


# ─────────────────────────────────────────────
# CLASSIFICATION GAZE
# ─────────────────────────────────────────────

def classify_gaze(df_gaze, tablets, timeline, frames_info=None):
    results, all_fix = [], {}

    for img in timeline:
        n      = img["image_num"]
        tab    = tablets[n]
        cd, cf = tab["debut"], tab["fin"]
        ts, te = tab["start_ms"], tab["end_ms"]
        iw, ih = tab["img_w"], tab["img_h"]
        # v13 : coins interpoles entre les instants des deux vues verifiees
        c_t0, c_t1 = img.get("corner_t0_ms", ts), img.get("corner_t1_ms", te)
        cdur = c_t1 - c_t0

        is_exclue = frames_info[n].get("exclue", False) if frames_info else False
        img_nom   = frames_info[n].get("image_nom") if frames_info else None
        mscore    = frames_info[n].get("match_score") if frames_info else None
        info = {k: v for k, v in img.items() if k not in ("corner_t0_ms", "corner_t1_ms")}
        win = (df_gaze["ts_ms"] >= img["start_ms"]) & (df_gaze["ts_ms"] < img["end_ms"])
        n_all = int(win.sum())
        n_ok = int((win & df_gaze["valid"]).sum())
        quality = {"n_samples": n_all,
                   "pct_valid": round(100 * n_ok / n_all, 1) if n_all else 0.0}
        empty = {**info, **quality, "image_nom": img_nom, "match_score": mscore, "exclue": is_exclue,
                 "fix_left": 0, "fix_right": 0, "fix_total": 0, "bias": None,
                 "premiere_fixation_roi": None, "premiere_fixation_x": None, "premiere_fixation_y": None}

        # Image exclue (croix) : ne pas analyser
        if is_exclue:
            results.append(empty)
            all_fix[n] = []
            continue

        mask   = win & df_gaze["valid"]                       # v13 : points valides seulement
        df_img = df_gaze.loc[mask, ["ts_ms", "x", "y"]].copy().sort_values("ts_ms").reset_index(drop=True)

        if df_img.empty:
            results.append(empty); all_fix[n] = []; continue

        def transform(row):
            alpha = max(0, min(1, (row["ts_ms"]-c_t0)/cdur if cdur > 0 else 0))
            c     = interp_corners(cd, cf, alpha)
            H     = build_H(c, iw, ih)
            pt    = cv2.perspectiveTransform(np.float32([[[row["x"]*iw, row["y"]*ih]]]), H)
            return pd.Series([float(pt[0][0][0]), float(pt[0][0][1])])

        rel = df_img.apply(transform, axis=1, result_type="expand")
        df_img = df_img.copy()
        df_img["rel_x"] = rel[0]
        df_img["rel_y"] = rel[1]
        # v12 : on garde les echantillons hors de l image pour le filtre I-VT
        # (les fixations hors image sont retirees dans apply_ivt)
        df_img = df_img[np.isfinite(df_img["rel_x"]) & np.isfinite(df_img["rel_y"])].copy()

        if df_img.empty:
            results.append(empty); all_fix[n] = []; continue

        fixs = apply_ivt(df_img)
        all_fix[n] = fixs

        prem_roi = prem_x = prem_y = None
        for f in fixs:
            if f['ROI'] in ['left','right']:
                prem_roi = 'G' if f['ROI']=='left' else 'D'
                prem_x   = round(f['center_x'], 4)
                prem_y   = round(f['center_y'], 4)
                break

        left  = sum(1 for f in fixs if f['ROI']=='left')
        right = sum(1 for f in fixs if f['ROI']=='right')
        total = left + right
        bias  = round((right-left)/total, 3) if total > 0 else None

        results.append({**info, **quality, "image_nom": img_nom, "match_score": mscore, "exclue": is_exclue,
                        "fix_left": left, "fix_right": right,
                        "fix_total": total, "bias": bias,
                        "premiere_fixation_roi": prem_roi,
                        "premiere_fixation_x":  prem_x,
                        "premiere_fixation_y":  prem_y})

    return pd.DataFrame(results), all_fix


# ─────────────────────────────────────────────
# SCANPATHS
# ─────────────────────────────────────────────

ROI_COLORS = {'left': '#2166AC', 'right': '#D6604D', 'centre': '#888888'}

LEGEND_EL = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#2166AC', ms=10, label='Fixation Gauche'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#D6604D', ms=10, label='Fixation Droite'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#888888', ms=10, label='Fixation Centre'),
    Line2D([0],[0], marker='*', color='w', markerfacecolor='gold',    ms=14, label='1ere fixation G/D'),
    Line2D([0],[0], color='#555', lw=1.5, label='Saccade'),
]


def setup_ax(ax):
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(1.02, -0.02)
    ax.set_aspect('equal')
    ax.set_facecolor('#F8F8F8')
    ax.axvspan(0, ROI_LEFT_MAX,  alpha=0.12, color='#2166AC')
    ax.axvspan(ROI_RIGHT_MIN, 1, alpha=0.12, color='#D6604D')
    ax.axvline(ROI_LEFT_MAX,  color='#2166AC', lw=1, ls='--', alpha=0.5)
    ax.axvline(ROI_RIGHT_MIN, color='#D6604D', lw=1, ls='--', alpha=0.5)
    ax.text(ROI_LEFT_MAX/2,      0.02, 'G', ha='center', va='top', color='#2166AC', fontsize=9, fontweight='bold')
    ax.text((ROI_RIGHT_MIN+1)/2, 0.02, 'D', ha='center', va='top', color='#D6604D', fontsize=9, fontweight='bold')


def draw_fixations(ax, fixs, prem_x, prem_y, prem_roi, color_override=None):
    if not fixs:
        ax.text(0.5, 0.5, 'Aucune\nfixation', ha='center', va='center',
                fontsize=8, color='gray', transform=ax.transAxes)
        return
    dur_max = max(f['duration'] for f in fixs) or 1
    xs = [f['center_x'] for f in fixs]
    ys = [f['center_y'] for f in fixs]
    for i in range(len(fixs)-1):
        ax.plot([xs[i],xs[i+1]], [ys[i],ys[i+1]],
                color=color_override or '#555', lw=1.0, alpha=0.5, zorder=1)
    for i, f in enumerate(fixs):
        color = color_override or ROI_COLORS.get(f['ROI'], '#888')
        size  = 8 + (f['duration']/dur_max)*17
        alpha = 0.4 + (i/max(len(fixs)-1,1))*0.4
        ax.plot(f['center_x'], f['center_y'], 'o', color=color, ms=size,
                alpha=alpha, markeredgecolor='white', markeredgewidth=0.8, zorder=2)
        ax.text(f['center_x'], f['center_y'], str(i+1), ha='center', va='center',
                fontsize=5, color='white', fontweight='bold', zorder=3)
    if prem_x is not None:
        ax.plot(prem_x, prem_y, '*', color='gold', ms=18, zorder=10,
                markeredgecolor='black', markeredgewidth=0.8)
        ax.text(prem_x, prem_y-0.09, f'1ere:{prem_roi}',
                ha='center', va='top', fontsize=6, color='black', fontweight='bold')


def get_prem(row):
    px = row.get('premiere_fixation_x')
    py = row.get('premiere_fixation_y')
    pr = row.get('premiere_fixation_roi')
    if px is None or (isinstance(px, float) and np.isnan(px)):
        return None, None, None
    return float(px), float(py), str(pr)


def scanpath_per_image(df_results, all_fix, participant, condition):
    n     = len(df_results)
    ncols = 5
    nrows = int(np.ceil(n/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*4, nrows*4.2))
    flat = list(axes.flat) if nrows>1 else (list(axes) if ncols>1 else [axes])
    fig.suptitle(f'Scanpath par image — {participant} — {condition}', fontsize=13, fontweight='bold')

    for idx, (_, row) in enumerate(df_results.sort_values('image_num').iterrows()):
        if idx >= len(flat): break
        ax  = flat[idx]
        n_i = int(row.get('image_num', idx+1))
        setup_ax(ax)
        px, py, pr = get_prem(row)
        draw_fixations(ax, all_fix.get(n_i,[]), px, py, pr)
        fl = int(row.get('fix_left',0))
        fr = int(row.get('fix_right',0))
        ax.set_title(f'Image {n_i} | G:{fl} D:{fr} | bias:{fmt_bias(row.get("bias"))}',
                     fontsize=7.5, pad=3)
        ax.tick_params(labelsize=5)
        ax.set_xlabel('x', fontsize=6)
        ax.set_ylabel('y', fontsize=6)

    for j in range(n, len(flat)):
        flat[j].set_visible(False)

    fig.legend(handles=LEGEND_EL, loc='lower center', ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out = SCANPATH_DIR / f"scanpath_{participant}_{condition}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close('all'); gc.collect()
    print(f"  -> Scanpath par image : {out}")


def scanpath_global(df_results, all_fix, participant, condition):
    import matplotlib.cm as cm
    fig, ax = plt.subplots(figsize=(10, 10))
    setup_ax(ax)
    ax.set_title(f'Scanpath global — {participant} — {condition}\nToutes images superposees',
                 fontsize=12, fontweight='bold')

    n_img = len(df_results)
    cmap  = plt.colormaps['tab10'].resampled(n_img) if hasattr(plt, 'colormaps') else cm.get_cmap('tab10', n_img)

    for idx, (_, row) in enumerate(df_results.sort_values('image_num').iterrows()):
        n_i  = int(row.get('image_num', idx+1))
        fixs = all_fix.get(n_i, [])
        col  = cmap(idx)
        if not fixs: continue
        draw_fixations(ax, fixs, *get_prem(row), color_override=col)

    legend_imgs = [Line2D([0],[0], marker='o', color='w', markerfacecolor=cmap(i),
                          ms=10, label=f'Image {i+1}') for i in range(n_img)]
    ax.legend(handles=legend_imgs, loc='upper right', fontsize=7, ncol=2, framealpha=0.8)
    ax.tick_params(labelsize=8)
    ax.set_xlabel('x (0=G, 1=D)', fontsize=9)
    ax.set_ylabel('y (0=haut)',    fontsize=9)
    fig.text(0.5, 0.01,
             'Cercles = fixations (taille proportionnelle a la duree) | Etoiles = 1ere fixation G/D',
             ha='center', fontsize=8, color='gray', style='italic')
    plt.tight_layout()
    out = SCANPATH_DIR / f"scanpath_GLOBAL_{participant}_{condition}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close('all'); gc.collect()
    print(f"  -> Scanpath global    : {out}")


# ─────────────────────────────────────────────
# PROCESS SESSION
# ─────────────────────────────────────────────

def process_session(session_dir, participant, condition):
    session_dir = Path(session_dir)
    tmp_dir     = DATA_DIR / "tmp_frames"

    print(f"\n{'='*55}")
    print(f"  Patient : {participant}   |   Condition : {condition}")
    print(f"{'='*55}")

    lines   = load_livedata(session_dir / "livedata.json.gz")
    to_data, a, b, n_vts = video_to_data(lines)
    old = old_video_offset(lines)
    print(f"  -> Synchronisation (vts, n = {n_vts}) : temps donnees = {a:.1f} ms + {b:.6f} x temps video")
    if old is not None:
        print(f"     (ancien calage evts : {old:.1f} ms ; ecart {old - a:+.0f} ms)")

    df_gaze  = extract_gaze_points(lines)
    print(f"  -> {len(df_gaze)} gaze points, {100*df_gaze['valid'].mean():.1f}% valides")

    video_path = session_dir / "fullstream.mp4"

    # Duree de la video
    dur = video_duration(video_path)
    dts = np.diff(np.sort(df_gaze.loc[df_gaze["valid"], "ts_ms"].values))
    print(f"  -> Intervalle median entre echantillons : {np.median(dts):.1f} ms "
          f"(~{1000/np.median(dts):.0f} Hz)")

    # ETAPE 1 : clic initial pour LOCALISER la tablette
    # On extrait une frame au milieu de la video pour le reperage
    frame_repere = str(tmp_dir / "repere.jpg")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    extract_frame(video_path, dur/2, frame_repere)
    print("  -> [ACTION 1/2] Localisez la tablette (4 coins)...")
    print("     (sert a detecter les images dans la zone tablette)")
    corners_repere = cliquer_4_coins(
        frame_repere,
        label=f"{participant} — {condition} | LOCALISER LA TABLETTE"
    )

    # ETAPE 2 : detection des images DANS la zone tablette
    print("  -> Detection des images (dans la zone tablette)...")
    blocks = detect_image_blocks(video_path, dur, REFS, corners_repere)
    print(f"  -> {len(blocks)} images detectees")

    if len(blocks) == 0:
        print("  ATTENTION : aucune image detectee !")
        return None

    # Timeline a partir des blocs detectes
    frames_info = preextract_all_frames(video_path, blocks, tmp_dir)

    timeline = []
    for blk in blocks:
        fi = frames_info[blk["position"]]
        timeline.append({
            "image_num":    blk["position"],
            "start_ms":     to_data(blk["t_start"]),
            "end_ms":       to_data(blk["t_end"]),
            "corner_t0_ms": to_data(fi["t_debut_ms"] / 1000),
            "corner_t1_ms": to_data(fi["t_fin_ms"] / 1000),
        })

    # Le clic de reperage sert de cadre initial pour la verification
    corners = corners_repere

    print("  -> [ACTION 2/2] Verification du cadre image par image...")
    tablets = verify_tablet(frames_info, timeline, corners, participant, condition)

    print("  -> Calcul fixations...")
    df_res, all_fix = classify_gaze(df_gaze, tablets, timeline, frames_info)
    df_res.insert(0, "condition",   condition)
    df_res.insert(0, "participant", participant)

    df_res["bias"] = df_res.apply(
        lambda r: round((r["fix_right"]-r["fix_left"])/r["fix_total"],3)
        if r["fix_total"]>0 else None, axis=1)

    fl = int(df_res["fix_left"].sum())
    fr = int(df_res["fix_right"].sum())
    ft = fl + fr
    df_res["fix_left_total_session"]  = fl
    df_res["fix_right_total_session"] = fr
    df_res["fix_total_session"]       = ft
    df_res["index_asymetrie"]         = round((fl-fr)/ft,3) if ft>0 else None
    n_val = df_res["premiere_fixation_roi"].notna().sum()
    n_g   = (df_res["premiere_fixation_roi"]=="G").sum()
    df_res["prop_premiere_fix_gauche"] = round(n_g/n_val,3) if n_val>0 else None

    # Affichage
    print("\n  Resultats :")
    print(df_res[["image_num","pct_valid","fix_left","fix_right","fix_total","bias",
                  "premiere_fixation_roi","premiere_fixation_x","premiere_fixation_y"]].to_string(index=False))
    print(f"\n  index_asymetrie      = {df_res['index_asymetrie'].iloc[0]}")
    print(f"  prop_premiere_fix_G  = {df_res['prop_premiere_fix_gauche'].iloc[0]}")

    # CSV
    df_save = df_res.copy()
    if OUTPUT_CSV.exists():
        df_old  = pd.read_csv(OUTPUT_CSV)
        df_old  = df_old[~((df_old['participant']==participant)&(df_old['condition']==condition))]
        df_save = pd.concat([df_old, df_res], ignore_index=True)
    df_save.to_csv(OUTPUT_CSV, index=False)
    print(f"  -> CSV : {OUTPUT_CSV}")

    # JSON fixations
    jdata = {}
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON) as f: jdata = json.load(f)
    jdata[f"{participant}_{condition}"] = {str(k): v for k,v in all_fix.items()}
    with open(OUTPUT_JSON,'w') as f: json.dump(jdata, f)
    print(f"  -> JSON : {OUTPUT_JSON}")

    # Scanpaths
    SCANPATH_DIR.mkdir(exist_ok=True)
    scanpath_per_image(df_res, all_fix, participant, condition)
    scanpath_global(df_res, all_fix, participant, condition)

    # Nettoyage frames
    for fi in frames_info.values():
        for p in [fi["path_debut"], fi["path_fin"]]:
            try:
                if os.path.exists(p): os.remove(p)
            except: pass

    return df_res


# ─────────────────────────────────────────────
# POINT D ENTREE
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Charger les 10 images de reference une seule fois
    print("Chargement des images de reference...")
    REFS = load_reference_images()
    if len(REFS) == 0:
        print("ATTENTION : aucune image de reference trouvee dans", REFERENCE_DIR)
        print("Les images seront detectees mais non identifiees (image_nom vide).")
        print("Pour identifier les images, placez vos PNG dans", REFERENCE_DIR)
        # On continue quand meme (la detection par contenu marche sans references)

    all_results = []

    # Lire les patients DEJA traites (dans le CSV) pour les sauter
    deja_faits = set()
    if OUTPUT_CSV.exists():
        try:
            df_existant = pd.read_csv(OUTPUT_CSV)
            for _, r in df_existant[["participant","condition"]].drop_duplicates().iterrows():
                # normaliser (enlever espaces) pour comparaison fiable
                deja_faits.add((str(r["participant"]).strip(), str(r["condition"]).strip()))
            print(f"  {len(deja_faits)} sessions deja dans le CSV (seront sautees)")
        except Exception as e:
            print(f"  (lecture CSV existant impossible : {e})")

    # Option : traiter une seule session, ex. python eyetracking_pipeline_usn.py APA10_pre
    import sys
    seule = sys.argv[1].strip().rstrip("/") if len(sys.argv) > 1 else None
    if seule:
        print(f"  Session demandee seulement : {seule}")

    for session_dir in sorted(DATA_DIR.iterdir()):
        if not session_dir.is_dir(): continue
        if seule and session_dir.name.strip() != seule: continue
        parts = session_dir.name.split("_")
        if len(parts) < 2 or not parts[0].startswith("APA"): continue

        participant = parts[0].strip()
        condition   = "_".join(parts[1:]).strip()
        gz  = session_dir / "livedata.json.gz"
        mp4 = session_dir / "fullstream.mp4"

        if not gz.exists() or not mp4.exists():
            print(f"  Fichiers manquants : {session_dir.name}")
            continue

        # Sauter si deja traite
        if (participant, condition) in deja_faits:
            print(f"  Deja traite, saute : {participant} {condition}")
            continue

        df = process_session(session_dir, participant, condition)
        if df is not None:
            all_results.append(df)

    print(f"\nTermine ! {len(all_results)} sessions traitees.")
    print(f"CSV     : {OUTPUT_CSV}")
    print(f"JSON    : {OUTPUT_JSON}")
    print(f"Scans   : {SCANPATH_DIR}/")
