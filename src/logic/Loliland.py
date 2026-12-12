"""Loliland research table. All coordinates are relative to the pink inner frame."""
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from logic.LinksGeneration import generateLinkMap
from utils import AppState


class StopBatch(Exception):
    pass


def loadRecipes(root):
    folder = Path(root) / 'configs/aspects_configs'
    versions = json.loads((folder / 'aspectsRecipes.json').read_text('utf8'))
    addons = json.loads((folder / 'addonsAspectsRecipes.json').read_text('utf8'))
    recipes = versions['4.2.2.0 - 4.2.3.5'].copy()
    for addon in ('Forbidden Magic', 'Magic Bees', 'Avaritia'):
        recipes.update(addons[addon])
    AppState.aspectRecipes = recipes
    return recipes


FREE_CELL_SCORE = .58


def spiralSignal(tile):
    gray = tile.convert('L').resize((24, 24))
    smooth = gray.filter(ImageFilter.GaussianBlur(2))
    return np.asarray(gray, dtype=np.float32) - np.asarray(smooth, dtype=np.float32)


def feature(image, listing):
    pixels = np.asarray(image.resize((16, 16)), dtype=np.float32)
    # The bottom part of inventory icons contains numbers, sometimes with a "k".
    pixels = pixels[:11 if listing else 16] - 93
    return pixels.flatten() / max(1, np.linalg.norm(pixels))


class Icons:
    def __init__(self, root, recipes):
        self.names = list(recipes)
        with Image.open(Path(root) / 'images/loliland_free_cell.png') as glyph:
            self.spiral = spiralSignal(glyph)[2:-2, 2:-2]
        self.spiralNorm = np.linalg.norm(self.spiral)
        self.vectors = {False: [], True: []}
        self.fieldInk, self.fieldAlpha = [], []
        for name in self.names:
            icon = Image.open(Path(root) / 'images/color' / (name + '.png')).convert('RGBA')
            # Premultiplied icon and opacity, to predict the change over the actual cell.
            ink = Image.new('RGB', icon.size)
            opacity = icon.getchannel('A')
            ink.paste(icon, mask=opacity)
            self.fieldInk.append(np.asarray(ink.resize((16, 16)), dtype=np.float32))
            self.fieldAlpha.append(np.asarray(opacity.resize((16, 16)), dtype=np.float32)[..., None] / 255)
            tile = Image.new('RGB', icon.size, (91, 95, 105))
            tile.paste(icon, mask=icon.getchannel('A'))
            for listing, vectors in self.vectors.items():
                vectors.append(feature(tile, listing))
        self.vectors = {key: np.stack(v) for key, v in self.vectors.items()}

        self.fieldInk = np.stack(self.fieldInk)
        self.fieldAlpha = np.stack(self.fieldAlpha)
        # Compare silhouettes independently of slot brightness, above the counter.
        shapes = self.fieldInk[:, :11] - self.fieldAlpha[:, :11] * np.array([67, 71, 82], dtype=np.float32)
        shapes -= shapes.mean(axis=(1, 2), keepdims=True)
        shapes = shapes.reshape(len(self.names), -1)
        self.listShapes = shapes / np.maximum(1, np.linalg.norm(shapes, axis=1, keepdims=True))

        field = self.fieldInk - self.fieldAlpha * np.array([90, 94, 110], dtype=np.float32)
        field -= field.mean(axis=(1, 2), keepdims=True)
        field = field.reshape(len(self.names), -1)
        self.fieldShapes = field / np.maximum(1, np.linalg.norm(field, axis=1, keepdims=True))

    def faintIcon(self, tile):
        # Match dim unconnected glyphs independently of brightness and pixel rounding.
        pixels = np.asarray(tile.resize((16, 16)), dtype=np.float32)
        pixels -= pixels.mean(axis=(0, 1), keepdims=True)
        nativeContrast = np.asarray(tile).std(axis=(0, 1)).max()
        if pixels.std() < 3 and nativeContrast < 3.4:
            return None
        padded = np.pad(pixels, ((1, 1), (1, 1), (0, 0)))
        variants = np.stack([padded[y:y+16, x:x+16].ravel() for y in range(3) for x in range(3)])
        variants /= np.maximum(1, np.linalg.norm(variants, axis=1, keepdims=True))
        scores = (self.fieldShapes @ variants.T).max(axis=1)
        runner, best = scores.argsort()[-2:]
        if scores[best] >= .77 and scores[best] - scores[runner] >= .14:
            return self.names[best]
        # Thin rings lose detail if shifted after downsampling. Align at native
        # resolution before resizing, allowing for 1px rounding on either edge.
        if nativeContrast >= 3.4:
            w, h = tile.size
            padded = Image.new('RGB', (w+4, h+4), tile.resize((1, 1)).getpixel((0, 0)))
            padded.paste(tile, (2, 2))
            samples = np.stack([
                np.asarray(padded.crop((x, y, x+w-2*d, y+h-2*d)).resize((16, 16)), dtype=np.float32)
                for d in (0, 1) for x in range(d, d+5) for y in range(d, d+5)
            ])
            samples -= samples.mean(axis=(1, 2), keepdims=True)
            samples = samples.reshape(len(samples), -1)
            samples /= np.maximum(1, np.linalg.norm(samples, axis=1, keepdims=True))
            scores = (self.fieldShapes @ samples.T).max(axis=1)
            runner, best = scores.argsort()[-2:]
            if scores[best] >= .78 and scores[best] - scores[runner] >= .14:
                return self.names[best]
        return None

    def offsetAlienis(self, frame, point, size):
        # Use real surrounding pixels: padding a clipped ring loses its outline.
        x, y = point
        samples = np.stack([
            np.asarray(crop(frame, (x+dx, y+dy), size+delta).resize((16, 16)), dtype=np.float32)
            for delta in (0, -2, 2) for dx in range(-4, 5) for dy in range(-4, 5)
        ])
        samples -= samples.mean(axis=(1, 2), keepdims=True)
        samples = samples.reshape(len(samples), -1)
        samples /= np.maximum(1, np.linalg.norm(samples, axis=1, keepdims=True))
        scores = (self.fieldShapes @ samples.T).max(axis=1)
        runner, best = scores.argsort()[-2:]
        return self.names[best] == 'alienis' and scores[best] >= .78 and scores[best]-scores[runner] >= .14

    def linkedIcon(self, tile):
        # A bright connection crosses the hollow glyph. Suppress cyan only for
        # this fallback, then compare against every icon at nearby centres.
        rgb = np.array(tile, dtype=np.int16)
        r, g, b = rgb.transpose(2, 0, 1)
        line = (b - r > 45) & (g - r > 25)
        if not .015 < line.mean() < .24:
            return None
        rgb[line] = (92, 96, 110)
        clean = Image.new('RGB', (tile.width + 4, tile.height + 4), (92, 96, 110))
        clean.paste(Image.fromarray(rgb.astype(np.uint8)), (2, 2))
        variants = np.stack([
            feature(clean.crop((x, y, x+w, y+h)), False)
            for inset in (0, 1)
            for w, h in [(tile.width-2*inset, tile.height-2*inset)]
            for x in range(inset, inset+5) for y in range(inset, inset+5)
        ])
        scores = (self.vectors[False] @ variants.T).max(axis=1)
        runner, best = scores.argsort()[-2:]
        if self.names[best] in ('vacuos', 'permutatio') and scores[best] >= .68 and scores[best]-scores[runner] >= .12:
            return self.names[best]
        return None

    def freeCellScore(self, tile):
        # Allow a two-pixel offset on the normalized glyph for rounded/scaled crops.
        windows = np.lib.stride_tricks.sliding_window_view(spiralSignal(tile), (20, 20))
        overlap = np.einsum('ijkl,kl->ij', windows, self.spiral)
        norm = np.linalg.norm(windows, axis=(-2, -1))
        # Reject near-flat regions even if noise happens to correlate.
        return float(np.where(windows.std(axis=(-2, -1)) >= .85,
                              overlap / np.maximum(1, norm * self.spiralNorm), 0).max())

    def isFreeCell(self, tile):
        return self.freeCellScore(tile) >= FREE_CELL_SCORE

    def confirmsPlacement(self, before, after, name, frame=None, point=None):
        # Unconnected aspects can be very faint. Cancel the unchanged paper/spiral
        # and compare the change's shape and colour rather than its brightness.
        base = np.asarray(before.resize((16, 16)), dtype=np.float32)
        delta = np.asarray(after.resize((16, 16)), dtype=np.float32) - base
        delta -= delta.mean(axis=(0, 1), keepdims=True)
        signal = np.linalg.norm(delta)
        if signal < 1.5 * np.sqrt(delta.size):
            return False
        if self.identify(after) == name or self.faintIcon(after) == name:
            return True

        if (name == 'alienis' and frame is not None and not self.isFreeCell(after)
                and self.offsetAlienis(frame, point, after.width)):
            return True
        if name in ('vacuos', 'permutatio') and self.linkedIcon(after) == name:
            return True

        expected = self.fieldInk - self.fieldAlpha * base
        expected -= expected.mean(axis=(1, 2), keepdims=True)
        vectors = expected.reshape(len(self.names), -1)
        scores = (vectors @ delta.ravel()) / (np.maximum(1, np.linalg.norm(vectors, axis=1)) * signal)
        second, first = scores.argsort()[-2:]
        return (self.names[first] == name and scores[first] >= .70
                and scores[first] - scores[second] >= .04)

    def identify(self, tile, listing=False):
        rgb = np.asarray(tile)
        visible = rgb[:int(len(rgb)*.66)] if listing else rgb
        if visible.std(axis=(0, 1)).max() < (10 if listing else 7):
            return None
        # A cyan glow can cover the upper half of Terra. Check its green silhouette.
        if listing and (rgb[:, :, 1] > 170).mean() > .08:
            clean = rgb.copy()
            clean[clean[:, :, 2] > 120] = 93
            terra = self.vectors[True][self.names.index('terra')]
            if terra @ feature(Image.fromarray(clean), True) > .68:
                return 'terra'
        if listing:
            pixels = np.asarray(tile.resize((16, 16)), dtype=np.float32)[:11]
            centered = pixels - pixels.mean(axis=(0, 1))
            shape = self.listShapes @ centered.ravel() / max(1, np.linalg.norm(centered))
            runner, best = shape.argsort()[-2:]
            if shape[best] >= .78 and shape[best] - shape[runner] >= .12:
                return self.names[best]
        scores = self.vectors[listing] @ feature(tile, listing)
        second, first = scores.argsort()[-2:]
        if scores[first] < .54 or scores[first] - scores[second] < .065:
            return None
        return self.names[first]


def locate(image):
    r, g, b = (np.asarray(ch) for ch in image.split()[:3])
    pink = (r > 230) & (g > 85) & (g < 160) & (b > 220)
    rows = np.flatnonzero(pink.sum(axis=1) > 450)
    for y in rows:
        xs = np.flatnonzero(pink[y])
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        for run in runs:
            if len(run) < 450:
                continue
            scale = len(run) / 1352
            bottom = round(y + 644 * scale)
            if bottom >= image.height or pink[bottom-2:bottom+3, run].mean(axis=1).max() < .9:
                continue
            if y + 985 * scale > image.height:
                raise StopBatch('Не видны все три ряда инвентаря.')
            return int(run[0]), int(y), scale
    raise StopBatch('Не найдена розовая рамка стола. Открой стол целиком.')


PAPER = (87, 159)
SAFE = (600, 45)  # Empty header between the two titles, away from the ink slot.


def slot(index):
    if not 0 <= index < 27:
        raise StopBatch('Номер ячейки вне инвентаря.')
    return round(397.5 + index % 9 * 69.6), round(811.5 + index // 9 * 69.6)


def crop(frame, point, size):
    x, y = point
    d = size / 2
    return frame.crop((round(x-d), round(y-d), round(x+d), round(y+d)))


def item(frame, point):
    a = np.asarray(crop(frame, point, 58), dtype=float)
    r, g, b = a.transpose(2, 0, 1)
    gold = (r > 145) & (r > g + 10) & (g > b + 20)
    if gold.mean() > .37 and gold[15:44, 16:42].mean() > .64:
        return 'note'
    # A solved scroll is rolled diagonally, with a research-specific ribbon colour.
    if (.055 < gold.mean() < .28 and gold[:22, 30:50].mean() > .21
            and gold[24:42, 3:25].mean() > .18 and r[:19, :20].mean() < 90
            and (r < 35).mean() > .045 and gold[:20, :20].mean() < .08):
        return 'solved'
    if point == PAPER:
        # The empty table slot shows a grey parchment silhouette.
        return 'empty' if np.percentile(r - b, 95) < 10 else 'other'
    return 'empty' if a.std(axis=(0, 1)).max() < 5 and 38 < r.mean() < 85 else 'other'


def noteCount(frame):
    return int(item(frame, PAPER) == 'note') + sum(item(frame, slot(i)) == 'note' for i in range(27))


def queue(frame, count):
    if count is None:
        count = noteCount(frame)
        if not count:
            raise StopBatch('Нет нерешённых свитков в столе и трёх рядах инвентаря.')
    if not 1 <= count <= 27:
        raise StopBatch('Выбери от 1 до 27 свитков.')
    state = item(frame, PAPER)
    cells = [item(frame, slot(i)) for i in range(27)]
    if state == 'solved':
        raise StopBatch('В столе готовый свиток. Выбери 1 для возврата без нового исследования.')
    if state == 'other' or (state == 'note' and 'empty' not in cells):
        raise StopBatch('Проверь слот стола и освободи ячейку для возврата свитка.')
    jobs = [(cells.index('empty'), True)] if state == 'note' else []
    jobs.extend((i, False) for i, value in enumerate(cells) if value == 'note')
    if len(jobs) < count:
        raise StopBatch(f'Найдено свитков: {len(jobs)} из {count}. Уменьши количество.')
    return jobs[:count]


def hexPoint(coord, pitch):
    x, y = coord
    return round(1000 + x * pitch * .8660254), round(343.5 + (y - (x % 2) / 2) * pitch)


def cells(radius):
    return {(x, y) for x in range(-radius, radius + 1)
            for y in range(-radius + (abs(x)+1)//2, radius - abs(x)//2 + 1)}


def readBoard(frame, icons):
    # Choose the grid supported by actual spiral glyphs, not by paper texture
    # or by an aspect landing in a plausible but wrongly spaced crop.
    candidates = []
    for pitch in (69.5, 60, 58, 55.5, 55, 52, 50):
        free, other = set(), {}
        quality = 0.
        for coord in cells(4):
            point = hexPoint(coord, pitch)
            if not 715 < point[0] < 1285 or not 96 < point[1] < 590:
                continue
            tile = crop(frame, point, pitch * .56)
            score = icons.freeCellScore(tile)
            if score >= FREE_CELL_SCORE:
                free.add(coord)
                quality += score
            else:
                # A panel edge can be high contrast too, but lacks icon detail
                # in both directions in the center of the cell.
                pixels = np.asarray(tile.resize((24, 24)), dtype=np.float32)[4:-4, 4:-4]
                if pixels.std(axis=(0, 1)).max() > 8 and all(
                        np.abs(np.diff(pixels, axis=axis)).max(axis=2).mean() > 1.5
                        for axis in (0, 1)):
                    other[coord] = tile
                elif icons.faintIcon(tile):
                    other[coord] = tile
        candidates.append((len(free), quality, pitch, free, other))
    _, _, pitch, free, other = max(candidates, key=lambda c: c[:2])
    if not free:
        raise StopBatch('Не удалось распознать сетку исследования. Проверь положение стола.')

    known, unknown = {}, set()
    # Only search for partially clipped rings on the chosen grid.
    for coord in cells(4) - free - other.keys():
        point = hexPoint(coord, pitch)
        if not 715 < point[0] < 1285 or not 96 < point[1] < 590:
            continue
        tile = crop(frame, point, pitch * .56)
        if np.asarray(tile).std(axis=(0, 1)).max() >= 3.4 and icons.offsetAlienis(frame, point, pitch * .56):
            known[coord] = 'alienis'
    for coord, tile in other.items():
        name = icons.identify(tile) or icons.faintIcon(tile)
        if name is None and icons.offsetAlienis(frame, hexPoint(coord, pitch), pitch * .56):
            name = 'alienis'
        if name is None:
            name = icons.linkedIcon(tile)
        if name is None:
            # GUI rounding can shift thin icons by two normalized pixels.
            # Keep the click grid fixed and require a clear match across all crops.
            x, y = hexPoint(coord, pitch)
            variants = np.stack([
                feature(crop(frame, (x + dx, y + dy), pitch * .56), False)
                for dx in range(-2, 3) for dy in range(-2, 3)
            ])
            scores = (icons.vectors[False] @ variants.T).max(axis=1)
            second, first = scores.argsort()[-2:]
            if scores[first] >= .74 and scores[first] - scores[second] >= .12:
                name = icons.names[first]
        if name:
            known[coord] = name
        else:
            unknown.add(coord)
    if unknown:
        raise StopBatch(f'Не распознаны значки на поле: {sorted(unknown)}.')
    if len(known) < 2:
        raise StopBatch('Не удалось распознать начальные аспекты. Проверь свиток.')
    return pitch, known, free


def solution(frame, icons, stopped):
    pitch, known, free = readBoard(frame, icons)
    moves = growLinks(known, free, stopped)
    if moves and moves.keys() <= free and connected(known | moves):
        return pitch, known, moves
    holes = cells(4) - free
    for _ in range(8):
        if stopped[0]:
            raise StopBatch('Остановлено.')
        result = generateLinkMap(known, holes, set(icons.names), stopped)
        moves = {p: name for p, name in (result or {}).items() if p not in known}
        if moves and moves.keys() <= free and connected(known | moves):
            return pitch, known, moves
    raise StopBatch('Нет проверенного решения для этой записки.')


def neighbors(point):
    x, y = point
    dy = 1 if x % 2 == 0 else -1
    return ((x, y-1), (x, y+1), (x-1, y), (x+1, y), (x-1, y+dy), (x+1, y+dy))


def growLinks(known, free, stopped):
    # Search cell and aspect together. Try another seed if a short bridge
    # blocks the only route to a remaining group.
    recipes = AppState.aspectRecipes
    links = {a: [b for b in recipes if a in recipes[b] or b in recipes[a]] for a in recipes}
    for seed in sorted(known):
        board = known.copy()
        while True:
            group = component(board, seed)
            if len(group) == len(board):
                return {p: board[p] for p in board.keys() - known.keys()}
            todo = deque((p, board[p], {}) for p in sorted(group))
            seen = set()
            while todo:
                if stopped[0]:
                    raise StopBatch('Остановлено.')
                point, aspect, path = todo.popleft()
                adjacent = neighbors(point)
                if any(q in board and q not in group and board[q] in links[aspect] for q in adjacent):
                    board.update(path)
                    break
                for q in adjacent:
                    if q not in free or q in board or q in path:
                        continue
                    for name in links[aspect]:
                        if (q, name) not in seen:
                            seen.add((q, name))
                            todo.append((q, name, path | {q: name}))
            else:
                break
    return {}


def connected(board):
    return len(component(board, next(iter(board)))) == len(board)


def component(board, seed):
    recipes = AppState.aspectRecipes
    reached = set()
    remaining = [seed]
    while remaining:
        p = remaining.pop()
        if p in reached:
            continue
        reached.add(p)
        for q in neighbors(p):
            if q in board and (board[p] in recipes[board[q]] or board[q] in recipes[board[p]]):
                remaining.append(q)
    return reached


def findAspect(frame, icons, name):
    for i in range(49):
        point = round(190.5 + i % 7 * 69.6), round(165 + i // 7 * 69.6)
        if icons.identify(crop(frame, point, 56), listing=True) == name:
            return point
    return None


def runBatch(table, count, progress):
    initial = table.frame()
    if item(initial, PAPER) == 'solved' and count == 1:
        # Recover a completed note without processing any additional inventory slots.
        dest = next((slot(i) for i in range(27) if item(initial, slot(i)) == 'empty'), None)
        if dest is None:
            raise StopBatch('Нет свободной ячейки для готового свитка.')
        table.verify()
        table.transfer(PAPER, dest)
        progress('Готовый свиток возвращён.')
        return 1
    jobs = queue(initial, count)
    count = len(jobs)
    for number, (index, inserted) in enumerate(jobs, 1):
        table.check()
        progress(f'Свиток {number}/{count} · ячейка {index+1}')
        cell = slot(index)
        if not inserted:
            table.transfer(cell, PAPER)
        frame = table.frame()
        if item(frame, PAPER) != 'note' or item(frame, cell) != 'empty':
            raise StopBatch('Не удалось подтвердить установку свитка.')
        pitch, known, moves = solution(frame, table.icons, table.stopped)
        for coord, name in sorted(moves.items(), key=lambda pair: pair[1]):
            table.check()
            progress(f'Свиток {number}/{count} · {name}')
            table.place(name, hexPoint(coord, pitch), pitch)
        table.verify()
        table.transfer(PAPER, cell)
        progress(f'Обработано {number} из {count}')
    return count
