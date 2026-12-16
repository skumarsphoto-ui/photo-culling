// KUMARSPHOTO Culling Studio: version log, newest first. Add an entry at the top for every release;
// the first entry is the version shown in the header and recorded with each culling.
self.KUMARS_VERSIONS = [
  { v: "3.0.0", date: "2026-12-16", title: "People and focus", changes: [
    "Recognises people across the shoot, suggests the couple and close family, and lets you correct anyone in the People panel.",
    "New shortlist for events: covers every person and every different group first, then the couple and family, then the best of the rest.",
    "New focus check measures blur on faces. A blurred person in front of a sharp background is now caught, and noise no longer hides blur.",
    "Finds small faces in group shots that were missed before.",
    "Eye check fixed: it measured eyes wrongly on photos that are not square. One blink in a group lowers the score instead of removing the photo.",
    "Photos with the same framing but different guests (stage photos) are no longer treated as duplicates.",
    "Version log added, and the version is recorded with each culling.",
  ] },
  { v: "2.1.0", date: "2026-12-15", title: "Learning and saved sessions", changes: [
    "Culling starts as soon as photos are added, with a step bar.",
    "The session is saved automatically and comes back after a refresh.",
    "Learns from every keep and reject, with a Learning & history panel.",
    "RAW files can be copied to any folder or drive. New look and a four-step guide.",
  ] },
  { v: "2.0.0", date: "2026-12-14", title: "Speed", changes: [
    "Photos are read several at a time, and small previews are saved in the browser.",
    "Changing a setting re-ranks instantly.",
    "Select many photos at once, copy matching RAW files, export a names list.",
    "Own address: culling.kumarsphoto.com.",
  ] },
  { v: "1.1.0", date: "2026-12-05", title: "RAW and guidance", changes: [
    "RAW files can be added.",
    "Progress and errors are shown while photos are read.",
    "How to use guide on the page.",
  ] },
  { v: "1.0.0", date: "2026-12-04", title: "First version", changes: [
    "Ranks photos by sharpness and exposure, flags closed eyes, groups duplicates.",
    "Keep or reject any photo and save the shortlist.",
  ] },
];
